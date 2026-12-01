"""收集课程全部 18 类资源的小样本；凭据仅从私人 .env 读取。"""

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import socket
import sys
from unittest.mock import patch
from urllib.parse import urlsplit

import pandas as pd
from arena_sdk.data import DataRequest

from research_common import (
    BEIJING, ROOT, connect, error_code, explain_error, last_closed_date,
    preflight, settings,
)


DESCRIPTIONS = {
    'reference.market.trading_calendar': ('交易日历', '识别交易日和上一交易日'),
    'market.stock.daily_bars': ('股票日线', '观察每日价格、成交量与成交额'),
    'market.stock.adjustment_factors': ('复权因子', '处理除权除息对历史价格的影响'),
    'market.stock.minute_bars': ('股票分钟线', '观察分钟级价格和成交，时间为分钟结束时刻'),
    'text.news.eastmoney_articles': ('财经新闻', '提取公司事件和情绪；只有日期，没有具体发布时间或股票代码'),
    'reference.stock.securities': ('证券基本信息', '股票名称、交易所与上市日期'),
    'market.stock.daily_limits': ('每日涨跌停价', '盘后历史边界，不能替代盘中的交易方向许可'),
    'market.stock.moneyflow_daily': ('每日资金流', '按成交单大小统计买卖量和额，不等于投资者身份'),
    'market.stock.margin_detail_daily': ('融资融券明细', '观察融资、融券及其余额变化'),
    'reference.stock.sw_industry_classify': ('申万行业分类', '行业分类层级，未提供股票与行业的对应关系'),
    'reference.stock.index_universe_daily': ('指数成分与权重', '沪深300、中证500和中证1000的历史成分信息'),
    'reference.stock.index_weight_panel': ('扩展指数成分与权重', '增加中证2000、中证A500成分及权重'),
    'market.index.daily_bars': ('指数日线', '观察指数价格；本资源的 symbol 表示指数代码'),
    'factor.csmar.ff5_daily': ('Fama-French五因子', '市场、规模、价值、盈利和投资风格因子；保留原始单位'),
    'factor.csmar.risk_free_rate_daily': ('无风险利率', '不同期限利率原始值；使用前核对CSMAR单位'),
    'fundamental.csmar.balance_sheet': ('资产负债表', '资产、负债和权益科目；可用时间应看公告日期，不是报表期末'),
    'fundamental.csmar.income_statement': ('利润表', '收入、费用和利润科目；可用时间应看公告日期'),
    'fundamental.csmar.cash_flow': ('现金流量表', '经营、投资、筹资现金流；可用时间应看公告日期'),
}

FIELD_LABELS = {
    'symbol': '股票或指数代码', 'trading_date': '交易日期', 'exchange': '交易所',
    'cal_date': '日历日期', 'is_open': '是否交易日', 'pretrade_date': '上一交易日',
    'open': '开盘价', 'high': '最高价', 'low': '最低价', 'close': '收盘价',
    'pre_close': '前收盘价', 'change': '涨跌额', 'pct_chg': '涨跌幅（原始单位）',
    'volume': '成交量', 'vol': '成交量（原始单位）', 'amount': '成交额',
    'date_time': '分钟结束时间（北京时间）', 'adjustment_factor': '复权因子',
    'published_date': '新闻发布日期', 'document_id': '新闻编号',
    'title': '新闻标题', 'url': '原文链接', 'content': '新闻正文', 'name': '证券名称',
    'listing_start_date': '上市起始日期', 'listing_end_date': '上市结束日期',
    'up_limit': '涨停价', 'down_limit': '跌停价', 'asset_type': '资产类型',
    'net_mf_vol': '净流入量', 'net_mf_amount': '净流入额',
    'rzye': '融资余额', 'rqye': '融券余额', 'rzmre': '融资买入额',
    'rqyl': '融券余量', 'rzche': '融资偿还额', 'rqchl': '融券偿还量',
    'rqmcl': '融券卖出量', 'rzrqye': '融资融券余额',
    'index_code': '行业指数代码', 'industry_name': '行业名称', 'level': '行业层级',
    'industry_code': '行业代码', 'is_pub': '发布标记', 'parent_code': '上级行业代码',
    'src': '分类来源', 'MarkettypeID': '市场类型编号', 'TradingDate': '交易日期',
    'Portfolios': '组合类别', 'RiskPremium1': '市场风险溢价1',
    'RiskPremium2': '市场风险溢价2', 'SMB1': '规模因子1', 'SMB2': '规模因子2',
    'HML1': '价值因子1', 'HML2': '价值因子2', 'RMW1': '盈利因子1',
    'RMW2': '盈利因子2', 'CMA1': '投资因子1', 'CMA2': '投资因子2',
    'Clsdt': '利率日期', 'Nrr1': '利率类别', 'Nrrdata': '利率原始值',
    'Nrrdaydt': '日利率原始值', 'Nrrwkdt': '周利率原始值', 'Nrrmtdt': '月利率原始值',
    'Stkcd': '股票代码', 'Accper': '报表期末日期', 'Typrep': '报表类型代码',
    'ShortName': '证券简称', 'IfCorrect': '更正标记', 'DeclareDate': '公告日期（原始文本）',
}


def field_label(name):
    if name in FIELD_LABELS:
        return FIELD_LABELS[name]
    for prefix, label in [('is_', '是否属于'), ('weight_', '成分权重：')]:
        if name.startswith(prefix):
            index = {'hs300': '沪深300', 'csi500': '中证500', 'csi1000': '中证1000',
                     'csi2000': '中证2000', 'a500': '中证A500'}.get(name[len(prefix):], name[len(prefix):])
            return label + index
    match = re.fullmatch(r'(buy|sell)_(sm|md|lg|elg)_(vol|amount)', name)
    if match:
        side, size, measure = match.groups()
        return {'sm': '小单', 'md': '中单', 'lg': '大单', 'elg': '超大单'}[size] + \
            {'buy': '买入', 'sell': '卖出'}[side] + {'vol': '量', 'amount': '额'}[measure]
    return '财务科目（课程字典未提供中文名称）'


def catalog():
    source = ROOT / 'vendor/student-pack/CUFEL-Q-Star-agent数据资源字典.md'
    text = source.read_text(encoding='utf-8')
    resources = []
    for rid, section in re.findall(r'^### `([^`]+)`[^\n]*\n(.*?)(?=^### |^## |\Z)', text, re.M | re.S):
        fields = []
        for name, dtype, note in re.findall(r'^\| `([^`]+)` \| ([^|]+) \|([^|]*)\|', section, re.M):
            fields.append({'name': name, 'dtype': dtype.strip(), 'note': note.strip(),
                           'label': field_label(name)})
        keys = re.findall(r'`([^`]+)`', re.search(r'^- \*\*键字段\*\*：(.+)$', section, re.M).group(1))
        supports_dates = bool(re.search(r'^- \*\*日期过滤\*\*：必填', section, re.M))
        supports_symbols = bool(re.search(r'^- \*\*`symbols`\*\*：支持', section, re.M))
        name, purpose = DESCRIPTIONS[rid]
        resources.append({'resource_id': rid, 'name': name, 'purpose': purpose,
                          'keys': keys, 'fields': fields, 'supports_dates': supports_dates,
                          'supports_symbols': supports_symbols})
    if len(resources) != 18 or {x['resource_id'] for x in resources} != set(DESCRIPTIONS):
        raise ValueError('课程字典与18类资源清单不一致，停止取数。')
    unavailable_section = text.split('## 3. 当前不可用的资源', 1)[1]
    unavailable = [{'resource_id': rid, 'reason': reason.strip()}
                   for rid, reason in re.findall(r'^\| `([^`]+)` \| ([^|]+) \|', unavailable_section, re.M)]
    return resources, unavailable, hashlib.sha256(source.read_bytes()).hexdigest()


@contextmanager
def campus_connection(interface, base_url):
    """仅指定服务的进程内连接绑定网卡；不更改系统代理、VPN或路由。"""
    if not interface:
        yield
        return
    if sys.platform != 'darwin':
        raise ValueError('--interface 当前只支持 macOS。')
    index = socket.if_nametoindex(interface)
    url = urlsplit(base_url)
    target = (url.hostname, url.port or 443)
    original = socket.create_connection
    missing = object()

    def create(address, timeout=missing, source_address=None, **kwargs):
        if tuple(address[:2]) != target:
            if timeout is missing:
                return original(address, source_address=source_address, **kwargs)
            return original(address, timeout, source_address=source_address, **kwargs)
        connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            connection.setsockopt(socket.IPPROTO_IP, 25, index)  # macOS IP_BOUND_IF
            connection.settimeout(socket.getdefaulttimeout() if timeout is missing else timeout)
            if source_address:
                connection.bind(source_address)
            connection.connect(address)
            return connection
        except BaseException:
            connection.close()
            raise

    with patch.object(socket, 'create_connection', create):
        yield


def json_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if hasattr(value, 'item'):
        return value.item()
    return value


def read_sample(remote, resource, start=None, end=None, symbols=None, limit=15):
    fields = tuple(x['name'] for x in resource['fields'])
    request = DataRequest(resource_id=resource['resource_id'], fields=fields,
                          start_date=start, end_date=end, symbols=symbols)
    result = remote.data.query(request)
    pieces, remaining = [], limit
    with result.iter_batches() as batches:
        for frame in batches:
            if tuple(frame.columns) != fields:
                raise ValueError('返回字段与请求不一致。')
            if len(frame):
                pieces.append(frame.head(remaining).copy())
                remaining -= len(pieces[-1])
                if remaining <= 0:
                    break
    sample = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=fields)
    if sample.duplicated(resource['keys']).any():
        raise ValueError('返回样本有重复键。')
    if start is not None and not sample.empty:
        date_field = next(x['name'] for x in resource['fields'] if x['dtype'] == 'date')
        if not sample[date_field].between(start, end).all():
            raise ValueError('样本日期超出请求区间。')
    return sample, {'start_date': str(start) if start else None,
                    'end_date': str(end) if end else None,
                    'symbols': list(symbols) if symbols else None}


def periods(resource, end):
    rid = resource['resource_id']
    if not resource['supports_dates']:
        return [(None, None)]
    if rid.startswith('fundamental.'):
        quarters = [date(y, m, d) for y in range(end.year, end.year - 4, -1)
                    for m, d in [(12, 31), (9, 30), (6, 30), (3, 31)]
                    if date(y, m, d) <= end]
        return [(q, q) for q in quarters[:8]]
    width = 0 if rid in {'market.stock.minute_bars', 'text.news.eastmoney_articles'} else 6
    candidates = [end, end - timedelta(days=7), end - timedelta(days=28),
                  date(end.year, 9, 30), date(end.year - 1, 12, 31),
                  date(end.year - 1, 6, 30), date(end.year - 2, 12, 31)]
    if rid == 'text.news.eastmoney_articles':
        # 新闻不支持按股票或文章ID过滤。单日正文仍可能超过平台上限，
        # 依次尝试近几天（含周末）和较早假期，绝不调高服务端限制。
        candidates = [end, end - timedelta(days=1), end.replace(day=1)] + [end - timedelta(days=i) for i in range(2, 8)] + [
            date(end.year, 10, 1), date(end.year, 1, 1),
            date(end.year - 1, 10, 1), date(end.year - 1, 1, 1)]
    result = []
    for stop in candidates:
        if stop <= end and (stop - timedelta(days=width), stop) not in result:
            result.append((stop - timedelta(days=width), stop))
    return result


def acquire(remote, resource, end, symbols, *, news_date=None):
    rid = resource['resource_id']
    attempts = []
    request_symbols = ('000300', '000905', '000852') if rid == 'market.index.daily_bars' else symbols
    request_symbols = request_symbols if resource['supports_symbols'] else None
    limit = 3 if rid.startswith('fundamental.') else (10 if rid == 'text.news.eastmoney_articles' else 15)
    ranges = [(news_date, news_date)] if news_date and rid == 'text.news.eastmoney_articles' else periods(resource, end)
    for start, stop in ranges:
        try:
            # 分别取每只股票，避免流式前15行样本只覆盖排序在前的标的。
            if request_symbols:
                frames, requests = [], []
                for symbol in request_symbols:
                    frame, request = read_sample(remote, resource, start, stop, (symbol,),
                                                 5 if rid != 'market.stock.minute_bars' else 10)
                    frames.append(frame)
                    requests.append(request)
                sample = pd.concat(frames, ignore_index=True)
            else:
                sample, request = read_sample(remote, resource, start, stop, None, limit)
                requests = [request]
            attempts.append({'start_date': str(start) if start else None,
                             'end_date': str(stop) if stop else None,
                             'status': 'OK' if not sample.empty else 'EMPTY'})
            if not sample.empty:
                return sample, requests, attempts
        except Exception as exc:
            code = error_code(exc)
            attempts.append({'start_date': str(start) if start else None,
                             'end_date': str(stop) if stop else None, 'status': code})
            # 流中断后实验适配器可能已关闭会话，不能在同一会话继续查询。
            if code not in {'DATA_NOT_AVAILABLE', 'DATA_RESULT_TOO_LARGE'}:
                raise
    return pd.DataFrame(columns=[x['name'] for x in resource['fields']]), [], attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', help='Mac校园网网卡，例如en0；仅绑定指定服务的本进程连接')
    parser.add_argument('--symbols', nargs='+', default=['000001', '600000', '600519'])
    parser.add_argument('--refresh', action='store_true', help='重新获取已有成功样本')
    parser.add_argument('--news-date', type=date.fromisoformat, help='已核实有新闻的样本日期')
    parser.add_argument('--news-headers-only', action='store_true', help='正文接口失败时，仅取新闻标题、链接和键字段，并明确记录缺失字段')
    args = parser.parse_args()
    if any(not re.fullmatch(r'[0-9]{6}', x) for x in args.symbols):
        parser.error('股票代码必须为六位数字。')
    resources, unavailable, digest = catalog()
    folder = ROOT / 'data' / 'all-resource-samples'
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / 'manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    old = {r['resource_id']: r for r in previous.get('resources', [])}
    manifest = {'created_at': datetime.now(BEIJING).isoformat(), 'schema_sha256': digest,
                'authorized_field_count': sum(len(r['fields']) for r in resources),
                'sampling': '每类少量原始记录；缺失字段单独标记；按键排序的便览样本，不是随机样本或回测数据集',
                'resources': [old.get(r['resource_id'], dict(r, status='NOT_FETCHED', sample_rows=0)) for r in resources],
                'unavailable_resources': unavailable}

    def save():
        temporary = manifest_path.with_suffix('.json.part')
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(manifest_path)

    try:
        cfg = settings()
        with campus_connection(args.interface, cfg['ARENA_BASE_URL']):
            preflight(cfg, timeout=12)
            with connect(cfg, timeout_seconds=100) as remote:
                calendar_spec = next(x for x in resources if x['resource_id'] == 'reference.market.trading_calendar')
                calendar = remote.data.query(DataRequest(resource_id=calendar_spec['resource_id'],
                    fields=tuple(x['name'] for x in calendar_spec['fields']))).read_all()
                end = last_closed_date(calendar, remote.data_cutoff)
                if args.news_date and args.news_date > end:
                    raise ValueError('新闻样本日期不能超过截止交易日。')
                manifest.update(data_cutoff=remote.data_cutoff.isoformat(), last_closed_date=str(end))
                print(f'连接成功，样本参考截止日：{end}。', flush=True)
                for i, spec in enumerate(resources, 1):
                    rid = spec['resource_id']
                    omitted = []
                    if rid == 'text.news.eastmoney_articles' and args.news_headers_only:
                        spec = dict(spec, fields=[f for f in spec['fields'] if f['name'] != 'content'])
                        omitted = ['content']
                    entry = dict(spec)
                    cache = folder / f'{rid}.json'
                    prior = old.get(rid)
                    if cache.exists() and not prior:
                        # 即使上次会话中断，已写完的每类JSON仍可独立恢复。
                        raw = cache.read_bytes()
                        cached = json.loads(raw)
                        if (cached.get('resource_id') == rid and cached.get('fields') == spec['fields']
                                and cached.get('records') and cached.get('requests')
                                and (not spec['supports_symbols'] or
                                     {s for q in cached['requests'] for s in (q.get('symbols') or [])} ==
                                     (set(('000300', '000905', '000852')) if rid == 'market.index.daily_bars' else set(args.symbols)))):
                            prior = dict(spec, status='PARTIAL_FIELDS' if omitted else 'OK',
                                sample_rows=len(cached['records']), requests=cached['requests'],
                                file=str(cache.relative_to(ROOT)), sha256=hashlib.sha256(raw).hexdigest(),
                                requested_symbols=args.symbols, fetched_at=cached.get('fetched_at'),
                                omitted_fields=omitted)
                    if (not args.refresh and prior and prior.get('status') in {'OK', 'PARTIAL_FIELDS'}
                            and prior.get('fields') == spec['fields'] and cache.exists()):
                        raw = cache.read_bytes()
                        if (prior.get('sha256') == hashlib.sha256(raw).hexdigest()
                                and prior.get('requests') and prior.get('sample_rows', 0) > 0
                                and prior.get('requested_symbols') == args.symbols
                                and (rid != 'text.news.eastmoney_articles' or not args.news_date or
                                     all(q.get('start_date') == str(args.news_date) and q.get('end_date') == str(args.news_date)
                                         for q in prior['requests']))):
                            manifest['resources'][i - 1] = prior
                            save()
                            print(f'[{i}/18] 复用 {spec["name"]}：{prior["sample_rows"]}条。', flush=True)
                            continue
                    try:
                        if rid == calendar_spec['resource_id']:
                            sample = calendar[calendar['cal_date'].between(end - timedelta(days=6), end)].copy()
                            requests, attempts = [{'start_date': None, 'end_date': None, 'symbols': None}], []
                        else:
                            sample, requests, attempts = acquire(remote, spec, end, tuple(args.symbols), news_date=args.news_date)
                        records = [{k: json_value(v) for k, v in row.items()} for row in sample.to_dict('records')]
                        payload = {'resource_id': rid, 'fetched_at': datetime.now(BEIJING).isoformat(),
                                   'fields': spec['fields'], 'requests': requests, 'records': records}
                        cache.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                        sample.to_csv(cache.with_suffix('.csv'), index=False, encoding='utf-8-sig')
                        entry.update(status=('PARTIAL_FIELDS' if omitted else 'OK') if records else 'EMPTY', sample_rows=len(records),
                                     requests=requests, attempts=attempts, file=str(cache.relative_to(ROOT)),
                                     sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
                                     requested_symbols=args.symbols, fetched_at=payload['fetched_at'])
                        if omitted:
                            entry.update(omitted_fields=omitted,
                                omission_reason='新闻正文完整查询与单独查询均未成功；正文未取得，不等于原始空值。')
                        print(f'[{i}/18] {spec["name"]}：{len(records)}条，{len(spec["fields"])}字段。', flush=True)
                    except Exception as exc:
                        entry.update(status=error_code(exc), sample_rows=0, error=explain_error(exc))
                        print(f'[{i}/18] {spec["name"]}：{entry["status"]}。', flush=True)
                        if entry['status'].startswith('REMOTE_') or entry['status'] == 'DATA_STREAM_INTERRUPTED':
                            manifest['resources'][i - 1] = entry
                            save()
                            raise
                    manifest['resources'][i - 1] = entry
                    save()
        count = sum(x.get('status') in {'OK', 'PARTIAL_FIELDS'} for x in manifest['resources'])
        gaps = sum(len(x.get('omitted_fields', [])) for x in manifest['resources'])
        manifest.update(status=('COMPLETE_WITH_FIELD_GAPS' if gaps else 'COMPLETE') if count == 18 else 'INCOMPLETE',
                        successful_resources=count, omitted_field_count=gaps)
        save()
        print(f'完成：{count}/18类有真实样本；保存在 data/all-resource-samples/。', flush=True)
        return 0 if count == 18 else 1
    except Exception as exc:
        manifest.update(status='INCOMPLETE', error=explain_error(exc))
        save()
        print(explain_error(exc), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
