"""手动验证本地模型与真实课程新闻。仅--ping/--news发起一次模型请求，不登录课程服务。"""

import argparse
from datetime import date, datetime, timezone, timedelta
import json
from pathlib import Path
import re
import socket
import ssl
import sys
import time
from urllib.parse import urlsplit

import certifi
from dotenv import dotenv_values
from arena_sdk.llm.openai_client import OpenAICompatibleLLMClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'submission'))
from news import baseline_event, extract_events, importance, match_companies, visible_articles

REQUIRED = ('ARENA_LLM_BASE_URL', 'ARENA_LLM_API_KEY', 'ARENA_LLM_MODEL')
DEFAULT_NAMES = ['沪电股份', '巨人网络', '比亚迪', '中信建投', '首创证券']
BEIJING = timezone(timedelta(hours=8))


class ManualCheckError(Exception):
    pass


def make_client():
    path = ROOT / '.env'
    if not path.is_file():
        raise ManualCheckError('ENV_FILE_MISSING：请编辑项目根目录的私人.env。')
    if sys.platform != 'win32' and path.stat().st_mode & 0o077:
        raise ManualCheckError('ENV_NOT_PRIVATE：请先运行 chmod 600 .env。')
    values = dotenv_values(path, interpolate=False)
    missing = [key for key in REQUIRED if not values.get(key)]
    if missing:
        raise ManualCheckError('MODEL_CONFIG_MISSING：请在.env填写 ' + '、'.join(missing))
    ca = values.get('ARENA_LLM_CA_FILE')
    if ca and not Path(ca).is_absolute():
        ca = str(ROOT / ca)
    if not ca:
        ca = certifi.where()  # python.org安装可能没有默认CA；使用可信根证书，仍严格校验。
    try:
        return OpenAICompatibleLLMClient(
            base_url=values[REQUIRED[0]], api_key=values[REQUIRED[1]], model=values[REQUIRED[2]],
            json_mode=values.get('ARENA_LLM_JSON_MODE') or 'json_object',
            timeout_seconds=float(values.get('ARENA_LLM_TIMEOUT_SECONDS') or 120), ca_file=ca)
    except (TypeError, ValueError):
        raise ManualCheckError('MODEL_CONFIG_INVALID：检查网址、模型名称、JSON模式和超时；不使用聊天网页地址。') from None


def diagnose_connection(client):
    """只检查DNS/TCP/TLS，不发送API密钥、不调用生成接口。"""
    url = urlsplit(client.base_url)
    host, port = url.hostname, url.port or (443 if url.scheme == 'https' else 80)
    report = {'api_key_sent':False, 'model_called':False, 'steps':[]}
    stage = 'DNS'
    start = time.monotonic()
    try:
        addresses = socket.getaddrinfo(host,port,type=socket.SOCK_STREAM)
        report['steps'].append({'stage':'DNS','status':'OK','address_count':len(addresses)})
        stage = 'TCP'
        with socket.create_connection((host,port),timeout=10) as raw:
            report['steps'].append({'stage':'TCP','status':'OK'})
            if url.scheme == 'https':
                stage = 'TLS'
                context = ssl.create_default_context(cafile=client.ca_file)
                with context.wrap_socket(raw,server_hostname=host) as connection:
                    report['steps'].append({'stage':'TLS','status':'OK','version':connection.version()})
        report['status'] = 'CONNECTION_OK_MODEL_NOT_CALLED'
    except Exception as exc:
        report['steps'].append({'stage':stage,'status':'FAILED','error_type':type(exc).__name__,
                                'certificate_verify_code':getattr(exc,'verify_code',None)})
        report['status'] = 'CONNECTION_FAILED_MODEL_NOT_CALLED'
    report['elapsed_seconds'] = round(time.monotonic()-start,2)
    return report


def safe_error(exc):
    info = getattr(exc, 'error_info', None)
    code = getattr(info, 'code', None) or getattr(exc, 'code', None)
    code = code if isinstance(code, str) and re.fullmatch(r'[A-Z0-9_]+', code) else type(exc).__name__
    # SDK原始异常可能包含服务端文本；只记录稳定码、HTTP状态和有限的排障标记。
    message = str(getattr(info, 'message', '') or getattr(exc, 'message', '') or exc)
    match = re.search(r'HTTP (\d{3})', message)
    return {'code':code, 'http_status':int(match[1]) if match else None,
            'token_parameter_mentioned':'max_completion_tokens' in message}


class RecordedClient:
    def __init__(self, client):
        self.client, self.calls, self.raw, self.failure = client, 0, None, None

    def generate_json(self, prompt, **kwargs):
        self.calls += 1
        try:
            response = self.client.generate_json(prompt, **kwargs)
            self.raw = dict(response.content)
            return response
        except Exception as exc:
            self.failure = safe_error(exc)
            raise


def load_sample(source, as_of, names, limit, require_bodies=False):
    source = source.resolve()
    if not source.is_relative_to(ROOT) or not source.is_dir():
        raise ManualCheckError('SOURCE_INVALID：样本目录须位于本项目内。')
    securities = json.loads((source / 'securities.json').read_text())['records']
    merged = {}
    # 只合并课程headers/bodies，不读取public-research-bodies.json。
    for folder in ['headers', 'bodies']:
        for path in sorted((source / folder).glob('*.json')):
            for row in json.loads(path.read_text())['records']:
                if row.get('content_source') == 'public_research_enrichment':
                    continue
                key = (row['published_date'], row['document_id'])
                merged[key] = {**merged.get(key, {}), **row}
    articles = visible_articles(list(merged.values()), as_of)
    groups = {}
    for article in articles:
        if require_bodies and not (isinstance(article.get('content'),str) and article['content'].strip()):
            continue
        hits = match_companies(article, securities)
        for company in hits:
            if names and company['name'] not in names:
                continue
            indicative = baseline_event(article, company)
            # 手动固定测试优先标题直接涉及该公司、且主体较清晰的材料；正式全量流程不使用此筛法。
            direct_title = bool(match_companies({'title':article['title']},[company]))
            priority = (not direct_title, len(hits)!=1,
                        indicative['event_type'] in ['other','procedural','price_report'],
                        -date.fromisoformat(article['published_date']).toordinal(), article['document_id'])
            groups.setdefault(company['symbol'], []).append((priority, article))
    for group in groups.values():
        group.sort(key=lambda pair:pair[0])
    selected, used = [], set()
    while groups and len(selected) < limit:
        for symbol in sorted(list(groups)):
            _, article = groups[symbol].pop(0)
            if not groups[symbol]:
                del groups[symbol]
            if article['document_id'] not in used:
                selected.append(article)
                used.add(article['document_id'])
            if len(selected) == limit:
                break
    if not selected:
        raise ManualCheckError('NO_SAMPLE：没有符合日期和公司名称的课程新闻；不能把空样本当成验证通过。')
    return selected, securities


def save(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def news_report(articles, result):
    lines = ['# 少量真实新闻与模型核对', '',
             '这是本地自带模型验证，不是课程平台模型验证，也不是收益回测。',
             '输入只有标题时，请只按标题核对；不要用事后网页补充来证明历史预测正确。', '',
             f'提取方法：{result["method"]}。问题列表：{", ".join(result["issues"]) or "无程序校验问题"}。', '',
             '## 输入新闻', '']
    for article in articles:
        lines += [f'### {article["document_id"]}｜{article["title"]}',
                  f'课程日期：{article["published_date"]}；有正文：{"是" if article.get("content") else "否"}', '',
                  article.get('content') or '输入仅有标题。', '']
    lines += ['## 经代码核对的事件', '']
    for event in result['events']:
        lines += [f'### {event["name"]}（{event["symbol"]}）｜{event["document_id"]}',
                  f'- 原文引用：{event["evidence_quote"]}',
                  f'- 类别/进展/方向：{event["event_type"]} / {event["stage"]} / {event["direction"]}',
                  f'- 新增事实：{event["incremental_fact"] or "未确定"}',
                  f'- 新旧关系：{event["information_change"]}；依据类型：{event["novelty_basis"]}',
                  f'- 影响解释：{event["reason"]}',
                  f'- 机会类型：{event["opportunity_type"]}',
                  f'- 影响强弱判断（LLM，materiality）：{event["materiality"]}',
                  f'- 影响判断依据：{event.get("materiality_basis_quote") or "材料未提供足够依据"}',
                  f'- 计分等级（代码，importance）：{importance(event)}/3；这是等级，不是已经衰减后的新闻分',
                  f'- 原文限制：{event.get("limitation_quote") or "未给出"}',
                  f'- 风险类别（risk_category）：{event["risk_category"]}',
                  f'- 风险确认状态（risk_claim_status）：{event["risk_claim_status"]}',
                  f'- 风险严重程度（risk_severity）：{event["risk_severity"]}', '']
    lines += ['## 人工核对后再决定是否通过', '',
              '- 公司、代码和原文主体是否一致？',
              '- 引用和数字是否确实来自输入？',
              '- 新旧、计划/实施/取消是否判断正确？资料不足是否保留未知？',
              '- 方向解释是否合理，限制条件是否遗漏？',
              '- 是否误把小回购、不减持、调查或转载当成重大机会/已确认危机？',
              '- 是否有未处理文档？空候选本身不算失败。', '',
              'materiality为unknown表示模型未确定影响强弱，不等于0分。新闻分统一[-1,1]，与0—3级计分等级不同。实际分数还需交易日、衰减和截止前行情；本脚本只做提取。',
              '三个风险字段分别回答“什么风险、确认到哪一步、严重到什么程度”；none只描述本条材料，不表示公司全面安全。', '',
              '结构和引用通过不等于语义正确；本报告不生成交易订单。', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-config', action='store_true', help='只查私人配置格式，不联网')
    mode.add_argument('--diagnose', action='store_true', help='只检查DNS/TCP/TLS，不发送密钥、不生成内容')
    mode.add_argument('--ping', action='store_true', help='真实调用一次模型，返回小JSON；可能计费')
    mode.add_argument('--preview', action='store_true', help='只选择和保存待测课程新闻，不联网')
    mode.add_argument('--news', action='store_true', help='对少量真实新闻调用一次模型；可能计费')
    parser.add_argument('--source', type=Path, default=ROOT/'data/news-study/20261119-body-check-1110')
    parser.add_argument('--as-of', type=date.fromisoformat, default=date(2026,11,18))
    parser.add_argument('--names', nargs='*', default=DEFAULT_NAMES)
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--require-bodies', action='store_true',help='只在手动样本选择中要求课程正文非空')
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 8:
        parser.error('首轮只用1—8条新闻。')
    output = ROOT/'output/news/manual-verification'
    try:
        if args.preview or args.news:
            articles, securities = load_sample(args.source, args.as_of, args.names, args.limit,args.require_bodies)
            save(output, 'selected-news.json', {'as_of':str(args.as_of), 'records':articles})
            print(f'已选择{len(articles)}条课程新闻，有正文{sum(bool(a.get("content")) for a in articles)}条。')
            print('样本：output/news/manual-verification/selected-news.json')
            if args.preview:
                print('PREVIEW_READY：未连接课程服务，也未调用模型。')
                return 0
        client = make_client()
        if args.check_config:
            print('CONFIG_FORMAT_OK：私人模型配置格式通过；尚未连接模型。')
            return 0
        if args.diagnose:
            report = diagnose_connection(client)
            save(output,'connection-diagnosis.json',report)
            print(json.dumps(report,ensure_ascii=False))
            return 0 if report['status'] == 'CONNECTION_OK_MODEL_NOT_CALLED' else 1
        stamp = datetime.now(BEIJING).isoformat()
        if args.ping:
            schema = {'type':'object','additionalProperties':False, 'required':['status'],
                      'properties':{'status':{'type':'string','enum':['ok']}}}
            response = client.generate_json('只返回一个JSON对象：{"status":"ok"}。不要加解释。',
                                            schema=schema, max_output_tokens=4096)
            if dict(response.content) != {'status':'ok'}:
                raise ManualCheckError('PING_CONTENT_INVALID：返回对象不符合小测试要求。')
            save(output, 'ping-result.json', {'time':stamp,'status':'REAL_JSON_CALL_OK',
                'response':dict(response.content),'course_platform_model_verified':False})
            print('REAL_JSON_CALL_OK：自带模型已真实返回有效JSON；尚未验证新闻理解。')
            return 0
        recorded = RecordedClient(client)
        start = time.monotonic()
        result = extract_events(articles, securities, str(args.as_of), llm=recorded,
                                available_seconds=700, source_complete=False)
        # 700仅用于独立本地检查的准入，不是正式prepare_daily的剩余预算。
        connected = recorded.calls == 1 and recorded.raw is not None and result['method'] == 'llm_json'
        status = ('NEWS_FORMAT_AND_QUOTES_OK_REVIEW_PENDING' if connected and not result['issues'] else
                  'NEWS_RESULT_NEEDS_REVIEW' if connected else 'NEWS_MODEL_CALL_FAILED')
        summary = {'time':stamp,'status':status,'real_model_response_received':connected,
                   'model_calls':recorded.calls,'elapsed_seconds':round(time.monotonic()-start,2),
                   'semantic_review':'not_completed','course_platform_model_verified':False,
                   'failure':recorded.failure,'result':result,'raw_model_content':recorded.raw}
        save(output, 'news-result.json', summary)
        (output/'人工核对.md').write_text(news_report(articles, result))
        print(status)
        print('结果：output/news/manual-verification/news-result.json')
        print('请阅读：output/news/manual-verification/人工核对.md')
        if recorded.failure:
            print(json.dumps(recorded.failure, ensure_ascii=False))
        return 0 if connected and not result['issues'] else 1
    except ManualCheckError as exc:
        print(str(exc))  # 仅打印本脚本固定文字和缺失的变量名，不打印变量值。
        return 1
    except Exception as exc:
        print('CHECK_FAILED：'+json.dumps(safe_error(exc),ensure_ascii=False))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
