"""下载新闻样例股票和中证500的日线；仅保存研究数据，不模拟成交。"""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

from arena_sdk.data import DataRequest

from collect_all_samples import campus_connection, json_value
from collect_news import write_json
from research_common import BEIJING, ROOT, connect, error_code, preflight, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True)
    parser.add_argument('--start', type=date.fromisoformat, required=True)
    parser.add_argument('--names', nargs='+', required=True)
    parser.add_argument('--interface')
    parser.add_argument('--equal-weight-reference', type=date.fromisoformat,
                        help='下载该日中证500成分股，构造明确标注的等权市场参照；不是官方指数')
    args = parser.parse_args()
    if not args.source.resolve().is_relative_to(ROOT):
        parser.error('仅支持本项目目录。')
    securities = json.loads((args.source / 'securities.json').read_text())['records']
    selected = [r for r in securities if r['name'] in args.names]
    if not selected or len(selected) > 30:
        parser.error('样例应为1—30家可明确匹配的公司。')
    config = settings()
    report = {'as_of': str(args.as_of), 'selected_symbols': [r['symbol'] for r in selected]}
    with campus_connection(args.interface, config['ARENA_BASE_URL']):
        preflight(config, timeout=6)
        with connect(config, timeout_seconds=30) as remote:
            end = args.as_of - timedelta(days=1)
            if remote.data_cutoff:
                end = min(end, remote.data_cutoff.astimezone(BEIJING).date() - timedelta(days=1))
            symbols = tuple(r['symbol'] for r in selected)
            for key, resource, fields, request_symbols in [
                ('stock_daily', 'market.stock.daily_bars', ('symbol', 'trading_date', 'open', 'close', 'pre_close', 'amount'), symbols),
                ('benchmark_daily', 'market.index.daily_bars', ('symbol', 'trading_date', 'open', 'close', 'pre_close'), ('000905',)),
            ]:
                try:
                    frame = remote.data.query(DataRequest(resource_id=resource, fields=fields,
                        start_date=args.start, end_date=end, symbols=request_symbols)).read_all()
                    if not frame.empty and (not frame['trading_date'].between(args.start, end).all()
                            or not frame['symbol'].isin(request_symbols).all()
                            or frame.duplicated(['symbol', 'trading_date']).any()):
                        raise ValueError('PRICE_DATA_QUALITY_ERROR')
                    rows = [{k: json_value(v) for k, v in row.items()} for row in frame.to_dict('records')]
                    write_json(args.source / f'{key}.json', {'resource_id': resource, 'records': rows})
                    report[key] = {'status': 'OK', 'rows': len(rows), 'end': str(end)}
                    print(f'{key}：{len(rows)}行。', flush=True)
                except Exception as exc:
                    report[key] = {'status': error_code(exc)}
                    print(f'{key}未完成：{error_code(exc)}。', flush=True)
                    break
            if args.equal_weight_reference:
                snapshot = args.equal_weight_reference
                if not args.start <= snapshot < args.as_of:
                    parser.error('成分快照必须在研究区间内且早于截止日。')
                universe = remote.data.query(DataRequest(
                    resource_id='reference.stock.index_universe_daily',
                    fields=('symbol', 'trading_date', 'is_csi500'),
                    start_date=snapshot - timedelta(days=90), end_date=snapshot)).read_all()
                if universe.empty:
                    raise ValueError('NO_PRIOR_CONSTITUENT_SNAPSHOT')
                actual_snapshot = max(universe['trading_date'])
                universe = universe.loc[universe['trading_date'].eq(actual_snapshot)]
                members = tuple(sorted(set(universe.loc[
                    universe['is_csi500'].astype(str).isin(['1', '1.0', 'True']), 'symbol'])))
                if not 400 <= len(members) <= 600:
                    raise ValueError('INVALID_CONSTITUENT_SNAPSHOT')
                reference_rows = []
                for offset in range(0, len(members), 100):
                    frame = remote.data.query(DataRequest(
                        resource_id='market.stock.daily_bars',
                        fields=('symbol', 'trading_date', 'close', 'pre_close'),
                        start_date=max(args.start, args.as_of - timedelta(days=8)), end_date=end,
                        symbols=members[offset:offset + 100])).read_all()
                    reference_rows += [{k: json_value(v) for k, v in row.items()}
                                       for row in frame.to_dict('records')]
                write_json(args.source / 'reference_constituents.json', {
                    'snapshot_date': str(actual_snapshot), 'requested_snapshot': str(snapshot),
                    'members': list(members), 'records': reference_rows})
                import math
                grouped = {}
                seen = set()
                for row in reference_rows:
                    key = (row['symbol'], row['trading_date'])
                    if key in seen or row['symbol'] not in members or not str(args.start) <= row['trading_date'] <= str(end):
                        raise ValueError('REFERENCE_DATA_QUALITY_ERROR')
                    seen.add(key)
                    previous, closing = row['pre_close'], row['close']
                    if previous and closing and previous > 0 and closing > 0 and math.isfinite(previous + closing):
                        grouped.setdefault(row['trading_date'], []).append(closing / previous - 1)
                reference = [{'trading_date': d, 'pre_close': 1.0, 'close': 1 + sum(rs) / len(rs),
                              'n_valid': len(rs), 'n_constituents': len(members)}
                             for d, rs in sorted(grouped.items()) if len(rs) >= len(members) * 0.9]
                write_json(args.source / 'market_reference.json', {
                    'method': 'snapshot_constituents_daily_equal_weight_mean',
                    'label': f'{actual_snapshot}可得中证500成分快照的等权参照；非当期真实指数',
                    'snapshot_date': str(actual_snapshot), 'minimum_coverage': 0.9, 'records': reference})
                report['equal_weight_reference'] = {'rows': len(reference), 'constituents': len(members),
                                                    'snapshot_date': str(actual_snapshot)}
                print(f'等权参照：{len(members)}只成分，{len(reference)}个完整度合格日期；非官方指数。', flush=True)
    write_json(args.source / 'price-manifest.json', report)
    return 0 if report.get('stock_daily', {}).get('status') == 'OK' else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'行情或参照取数未完成：{error_code(exc)}；请检查已保存文件和覆盖日期。')
        raise SystemExit(1) from None
