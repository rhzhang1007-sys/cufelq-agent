"""完整读取指定日期的课程新闻；可显式采样，不打印凭据。"""

import argparse
from datetime import date, datetime, timedelta
import hashlib
import heapq
import json
from pathlib import Path

from arena_sdk.data import DataRequest

from collect_all_samples import campus_connection, json_value
from research_common import BEIJING, ROOT, connect, error_code, explain_error, preflight, settings


HEADERS = ("published_date", "document_id", "title", "url")


def collect_rows(data, request, limit=None):
    """默认保留完整流；显式给limit时才按文档键哈希采样。"""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('INVALID_SAMPLE_LIMIT')
    sample, complete, total, seen = [], [], 0, set()
    with data.query(request).iter_batches() as batches:
        for frame in batches:
            if tuple(frame.columns) != request.fields:
                raise ValueError("FIELD_MISMATCH")
            for values in frame.itertuples(index=False, name=None):
                row = {key: json_value(value) for key, value in zip(request.fields, values)}
                key = (str(row.get('published_date', '')), str(row.get('document_id', row.get('symbol', ''))))
                if key in seen:
                    raise ValueError("DUPLICATE_SOURCE_KEY")
                seen.add(key)
                if request.start_date and not (str(request.start_date) <= key[0] <= str(request.end_date)):
                    raise ValueError("SOURCE_DATE_OUT_OF_RANGE")
                total += 1
                if limit is None:
                    complete.append(row)
                    continue
                rank = int(hashlib.sha256('|'.join(key).encode()).hexdigest(), 16)
                entry = (-rank, '|'.join(key), row)
                if len(sample) < limit:
                    heapq.heappush(sample, entry)
                elif entry[:2] > sample[0][:2]:
                    heapq.heapreplace(sample, entry)
    rows = sorted(complete if limit is None else (item[2] for item in sample),
                  key=lambda r:(str(r.get('published_date','')),str(r.get('document_id',r.get('symbol','')))))
    return rows, total


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.part')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True, help='研究截止日；只允许该日以前的新闻')
    parser.add_argument('--start', type=date.fromisoformat, required=True)
    parser.add_argument('--end', type=date.fromisoformat, required=True)
    parser.add_argument('--interface', help='Mac校园网网卡，例如en0')
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument('--all', action='store_true', help='完整保留指定日期所有返回记录（默认）')
    retention.add_argument('--max-records-per-day', type=int, help='仅研究抽样时显式设置1—10000')
    parser.add_argument('--with-bodies', action='store_true', help='标题完成后，逐日另开会话尝试课程正文')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/news-study')
    args = parser.parse_args()
    if (not args.start <= args.end < args.as_of
            or args.max_records_per_day is not None and not 1 <= args.max_records_per_day <= 10000):
        parser.error('需满足 start <= end < as-of；每日样本数1—10000。')
    if (args.end - args.start).days > 14:
        parser.error('初步样本最多15个自然日。')
    folder = args.out.resolve()
    if not folder.is_relative_to(ROOT):
        parser.error('数据必须保存在本项目内。')
    manifest = {'as_of': str(args.as_of), 'requested_start': str(args.start),
                'requested_end': str(args.end),
                'sampling': 'stable_document_hash' if args.max_records_per_day else 'none_all_records',
                'max_records_per_day': args.max_records_per_day, 'days': [], 'status': 'STARTED'}
    config = settings()
    try:
        with campus_connection(args.interface, config['ARENA_BASE_URL']):
            preflight(config, timeout=6)
            with connect(config, timeout_seconds=30) as remote:
                cutoff = remote.data_cutoff
                manifest['server_cutoff'] = cutoff.isoformat() if cutoff else None
                if cutoff and args.end >= cutoff.astimezone(BEIJING).date():
                    raise ValueError('REQUEST_EXCEEDS_SERVER_CUTOFF')
                securities = remote.data.query(DataRequest(
                    resource_id='reference.stock.securities',
                    fields=('symbol', 'exchange', 'name', 'listing_start_date', 'listing_end_date'),
                )).read_all()
                write_json(folder / 'securities.json', {'records': [
                    {k: json_value(v) for k, v in r.items()} for r in securities.to_dict('records')]})
                calendar = remote.data.query(DataRequest(
                    resource_id='reference.market.trading_calendar',
                    fields=('exchange', 'cal_date', 'is_open', 'pretrade_date'),
                )).read_all()
                write_json(folder / 'calendar.json', {'records': [
                    {k: json_value(v) for k, v in r.items()} for r in calendar.to_dict('records')]})
                print(f'证券名称表 {len(securities)} 行，交易日历 {len(calendar)} 行。', flush=True)
                current = args.start
                while current <= args.end:
                    request = DataRequest(resource_id='text.news.eastmoney_articles', fields=HEADERS,
                                          start_date=current, end_date=current)
                    rows, total = collect_rows(remote.data, request, args.max_records_per_day)
                    payload = {'resource_id': request.resource_id, 'fields': list(HEADERS),
                               'date': str(current), 'source_rows': total, 'sample_rows': len(rows),
                               'stream_complete': True, 'sampled': total > len(rows), 'records': rows}
                    path = folder / f'headers/{current}.json'
                    write_json(path, payload)
                    manifest['days'].append({k: payload[k] for k in ['date', 'source_rows', 'sample_rows', 'stream_complete', 'sampled']})
                    manifest['days'][-1]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                    write_json(folder / 'manifest.json', manifest)
                    print(f'{current}：源记录 {total} 条，保留 {len(rows)} 条标题。', flush=True)
                    current += timedelta(days=1)
            if args.with_bodies:
                # 正文流失败可能关闭会话；标题已经保存，单独会话只做一次尝试。
                manifest['body_attempts'] = []
                current = args.start
                while current <= args.end:
                    try:
                        with connect(config, timeout_seconds=35) as remote:
                            fields = HEADERS + ('content',)
                            request = DataRequest(resource_id='text.news.eastmoney_articles', fields=fields,
                                                  start_date=current, end_date=current)
                            rows, total = collect_rows(remote.data, request, args.max_records_per_day)
                            write_json(folder / f'bodies/{current}.json', {
                                'fields':list(fields),'date':str(current),'source_rows':total,
                                'sampled':total>len(rows),'stream_complete':True,'records':rows})
                            attempt = {'date':str(current),'status':'OK','source_rows':total,
                                       'nonempty_sample_bodies':sum(bool(r.get('content')) for r in rows)}
                            print(f'{current}正文查询完成：保留{len(rows)}条，有正文{attempt["nonempty_sample_bodies"]}条。',flush=True)
                    except Exception as exc:
                        attempt = {'date':str(current),'status':error_code(exc)}
                        print(f'{current}正文未取得：{error_code(exc)}；已保存的标题不受影响。',flush=True)
                    manifest['body_attempts'].append(attempt)
                    manifest['body_attempt'] = attempt
                    write_json(folder/'manifest.json',manifest)
                    current += timedelta(days=1)
        manifest['status'] = 'HEADERS_READY'
        write_json(folder / 'manifest.json', manifest)
        return 0
    except Exception as exc:
        manifest['status'] = 'INCOMPLETE'
        manifest['error_code'] = error_code(exc)
        write_json(folder / 'manifest.json', manifest)
        print(explain_error(exc), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
