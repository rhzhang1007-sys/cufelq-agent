"""对照检查课程新闻标题/正文通道；无模型调用，不修改SDK或绕过服务限制。"""

import argparse
from contextlib import contextmanager
from datetime import date, datetime
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import arena_remote.resources as transport
from arena_sdk.data import DataRequest

from collect_all_samples import campus_connection
from collect_news import HEADERS, collect_rows, write_json
from research_common import BEIJING, ROOT, connect, error_code, explain_error, preflight, settings

RESOURCE = 'text.news.eastmoney_articles'


@contextmanager
def observe_protocol(trace):
    """本地临时观测：只记录状态、字段类型和空值数量，原样转发数据，不记录会话或凭据。"""
    original_call = transport._HTTPResourceChannel.call
    original_request = transport._HTTPResourceChannel._request_json
    original_client = transport._make_http_client

    def client(*args,**kwargs):
        instance = original_client(*args,**kwargs)
        def response_headers(response):
            if response.request.method=='POST' and response.request.url.path.endswith('/calls'):
                length = response.headers.get('Content-Length','')
                trace.setdefault('http_responses',[]).append({
                    'operation':trace.get('last_operation'),'status':response.status_code,
                    'content_encoding':response.headers.get('Content-Encoding','identity'),
                    'content_length':int(length) if length.isdigit() else None,
                    'content_type':response.headers.get('Content-Type','').split(';',1)[0]})
        instance.event_hooks['response'].append(response_headers)
        return instance

    def request(channel,*args,**kwargs):
        try:
            return original_request(channel,*args,**kwargs)
        except transport._HTTPFailure as exc:
            trace.setdefault('http_failures',[]).append({'status':exc.status,'malformed':exc.malformed})
            raise

    def call(channel,operation,body):
        trace['last_operation'] = operation
        trace['frame_limit_bytes'] = channel._limit
        try:
            reply = original_call(channel,operation,body)
        except Exception as exc:
            trace['failed_operation'] = operation
            trace['public_error'] = error_code(exc)
            raise
        if operation == 'data.open':
            trace['open_columns'] = reply.get('columns')
            trace['open_dtypes'] = reply.get('dtypes')
        if operation == 'data.next' and isinstance(reply.get('batch'),dict):
            trace['wire_batches'] = trace.get('wire_batches',0)+1
            for column in reply['batch'].get('columns',[]):
                if isinstance(column,dict) and column.get('name') == 'content':
                    values = column.get('values',[])
                    if isinstance(values,list):
                        trace['wire_content_nulls'] = trace.get('wire_content_nulls',0)+sum(v is None for v in values)
                        trace['wire_content_nonstring_types'] = sorted(set(trace.get('wire_content_nonstring_types',[])) |
                                                                      {type(v).__name__ for v in values if not isinstance(v,str)})
        return reply

    with patch.object(transport._HTTPResourceChannel,'call',call), patch.object(transport._HTTPResourceChannel,'_request_json',request), patch.object(transport,'_make_http_client',client):
        yield


def probe(config,fields,target,timeout):
    trace = {}
    result = {'fields':list(fields),'date':str(target),'stream_complete':False}
    start = time.monotonic()
    rows = []
    try:
        with observe_protocol(trace):
            with connect(config,timeout_seconds=timeout) as remote:
                cutoff = remote.data_cutoff
                if cutoff and target >= cutoff.astimezone(BEIJING).date():
                    raise ValueError('TARGET_NOT_BEFORE_SERVER_CUTOFF')
                request = DataRequest(resource_id=RESOURCE,fields=fields,start_date=target,end_date=target)
                rows,total = collect_rows(remote.data,request)
                result.update(status='OK',stream_complete=True,source_rows=total,
                              nonempty_bodies=sum(isinstance(r.get('content'),str) and bool(r['content'].strip()) for r in rows),
                              null_bodies=sum('content' in r and r['content'] is None for r in rows),
                              empty_string_bodies=sum('content' in r and isinstance(r['content'],str) and not r['content'].strip() for r in rows))
    except Exception as exc:
        result['status'] = error_code(exc)
    result.update(elapsed_seconds=round(time.monotonic()-start,2),protocol=trace)
    return result,rows


def diagnosis(attempts):
    headers = attempts.get('headers',{})
    bodies = [attempts.get(name,{}) for name in ['full_body','minimal_body']]
    if any(r.get('stream_complete') and r.get('nonempty_bodies',0)>0 for r in bodies):
        return 'COURSE_BODY_AVAILABLE'
    if headers.get('stream_complete') and headers.get('source_rows',0) == 0:
        return 'NO_NEWS_ON_DATE_CANNOT_VALIDATE_BODY'
    if any(r.get('stream_complete') and r.get('source_rows',0)>0 for r in bodies):
        return 'COURSE_BODY_READABLE_BUT_EMPTY'
    if headers.get('stream_complete') and headers.get('source_rows',0)>0:
        return 'HEADERS_AVAILABLE_BODY_CHANNEL_FAILED'
    return 'CONNECTION_OR_HEADER_QUERY_FAILED'


def frame_overflow(attempt):
    trace = attempt.get('protocol',{})
    limit = trace.get('frame_limit_bytes')
    if not isinstance(limit,int):
        return None
    for response in trace.get('http_responses',[]):
        length = response.get('content_length')
        if (response.get('operation')=='data.next' and response.get('status')==200
                and response.get('content_encoding')=='identity' and isinstance(length,int) and length>limit):
            return {'cause':'RESPONSE_EXCEEDS_NEGOTIATED_FRAME_LIMIT','frame_limit_bytes':limit,
                    'response_content_length':length,'excess_bytes':length-limit}
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',type=date.fromisoformat,default=date(2026,11,11))
    parser.add_argument('--interface',help='本机校园网网卡，例如en0')
    parser.add_argument('--timeout',type=float,default=90)
    parser.add_argument('--reference',type=Path,default=ROOT/'data/news-study/20261118-nonempty')
    parser.add_argument('--out',type=Path,default=ROOT/'data/news-study/20261119-body-check')
    args = parser.parse_args(argv)
    output,reference = args.out.resolve(),args.reference.resolve()
    if not output.is_relative_to(ROOT) or not reference.is_relative_to(ROOT) or not 5 <= args.timeout <= 180:
        parser.error('目录须位于本项目内；超时5—180秒。')
    report = {'time':datetime.now(BEIJING).isoformat(),'resource_id':RESOURCE,'date':str(args.date),
              'sdk_version':'0.2.7','research_adapter_version':'0.0.1',
              'model_called':False,'attempts':{}}
    try:
        config = settings()
        with campus_connection(args.interface,config['ARENA_BASE_URL']):
            preflight(config,timeout=8)
            for mode,fields in [('headers',HEADERS),('full_body',HEADERS+('content',)),
                                ('minimal_body',('published_date','document_id','content'))]:
                print(f'开始{mode}：{args.date}，超时上限{args.timeout:g}秒。',flush=True)
                attempt,rows = probe(config,fields,args.date,args.timeout)
                overflow = frame_overflow(attempt)
                if overflow:
                    attempt['frame_overflow'] = overflow
                report['attempts'][mode] = attempt
                print(json.dumps({'mode':mode,**{k:v for k,v in attempt.items() if k!='protocol'}},ensure_ascii=False),flush=True)
                if attempt.get('stream_complete'):
                    folder = 'headers' if mode=='headers' else ('bodies' if mode=='full_body' else 'minimal-bodies')
                    write_json(output/f'{folder}/{args.date}.json',
                               {'resource_id':RESOURCE,'fields':list(fields),'date':str(args.date),
                                'source_rows':len(rows),'sample_rows':len(rows),'sampled':False,
                                'stream_complete':True,'records':rows})
                if mode == 'full_body' and attempt.get('stream_complete') and attempt.get('nonempty_bodies',0)>0:
                    break  # 完整正文已通，无需再开一轮最小字段查询。
                if attempt['status'].startswith('REMOTE_'):
                    break  # 登录/授权/限流错误不连续尝试。
        report['status'] = diagnosis(report['attempts'])
        full_path = output/f'bodies/{args.date}.json'
        minimal_path = output/f'minimal-bodies/{args.date}.json'
        header_path = output/f'headers/{args.date}.json'
        if (report['attempts'].get('headers',{}).get('stream_complete')
                and not report['attempts'].get('full_body',{}).get('stream_complete') and minimal_path.exists() and header_path.exists()
                and report['attempts'].get('minimal_body',{}).get('stream_complete')):
            headers = json.loads(header_path.read_text())['records']
            bodies = json.loads(minimal_path.read_text())['records']
            index = {(r['published_date'],r['document_id']):r for r in bodies}
            if len(index) == len(headers) and all((r['published_date'],r['document_id']) in index for r in headers):
                combined = [{**r,'content':index[(r['published_date'],r['document_id'])]['content']} for r in headers]
                write_json(full_path,{'resource_id':RESOURCE,'fields':list(HEADERS+('content',)),
                                      'source_rows':len(combined),'sampled':False,'stream_complete':True,
                                      'joined_by_course_keys':True,'records':combined})
        for name in ['securities.json','calendar.json']:
            if (reference/name).is_file() and not (output/name).exists():
                output.mkdir(parents=True,exist_ok=True)
                shutil.copy2(reference/name,output/name)
        write_json(output/'body-diagnosis.json',report)
        public = ROOT/'output/news/body-diagnosis'
        write_json(public/f'{args.date}.json',report)
        lines = ['# 课程新闻正文对照查询','',f'日期：{args.date}；资源：{RESOURCE}。',
                 f'状态：{report["status"]}。SDK 0.2.7 / 研究适配器0.0.1。',
                 '查询按课程DataRequest发起；每次使用新会话；未调用模型；未修改SDK或关闭证书验证。','',
                 '```json',json.dumps(report['attempts'],ensure_ascii=False,indent=2),'```','']
        support_note = public/f'{args.date}-给课程技术支持的诊断说明.md'
        if report['status'] != 'COURSE_BODY_AVAILABLE':
            support_note.write_text('\n'.join(lines))
        elif support_note.is_file():
            support_note.unlink()  # 修复成功后不再保留同日过时故障说明。
        print('诊断状态：'+report['status'],flush=True)
        print(f'诊断记录：output/news/body-diagnosis/{args.date}.json',flush=True)
        print('新数据目录：'+str(output.relative_to(ROOT)),flush=True)
        return 0 if report['status']=='COURSE_BODY_AVAILABLE' else 1
    except Exception as exc:
        report.update(status='SETUP_FAILED',error_code=error_code(exc))
        write_json(ROOT/f'output/news/body-diagnosis/{args.date}.json',report)
        print(explain_error(exc),flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
