"""股池唯一运行模块：参数、学校取数、股票风格和证券类型。

对外入口 build_classified_pool；新闻候选用 attach_event_candidates。
分类描述特征，不给评分加分，不产生订单；仓位限额由后续portfolio.py统一执行。
"""


from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
import re
import time as clock_time

import numpy as np
import pandas as pd
from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError

# ======================================================================
# 参数：股池与股票风格
# ======================================================================


@dataclass(frozen=True)
class PoolConfig:
    target_size: int = 75
    buffer_rank: int = 110
    reserve_size: int = 60
    # 无昨日State输入：每次从最近4次周更重建。首周为种子，非无限期缓存。
    replay_weeks: int = 4
    expected_members: int = 500
    symbol_batch: int = 80
    # A12 口径：75个交易日覆盖60日均线及其5日前比较(65日)、60日动量与60日风险分类窗口。
    history_days: int = 75
    flow_days: int = 20
    # 实测核定（data/all-resource-samples）：moneyflow_daily 金额单位为万元，daily_bars.amount 为元。
    flow_unit_scale: float = 10000.0
    # A12 筛选开关与趋势门槛参数（均为研究试验值）
    mainboard_only: bool = True
    exclude_st: bool = True
    enable_trend_filter: bool = True
    trend_ma_days: int = 60
    trend_slope_days: int = 5
    trend_price_ratio: float = 0.97
    trend_slope_ratio: float = 0.992
    quality_exempt_quantile: float = 0.65
    quality_exempt_min_roe: float = 2.0
    quality_exempt_min_cfoa: float = 0.0


@dataclass(frozen=True)
class StyleConfig:
    defensive_percentile: float = 0.40
    high_risk_percentile: float = 0.70
    min_down_sessions: int = 12
    vol_days: int = 60
    annual_sessions: int = 252
    min_reference_count: int = 30
    min_reference_fraction: float = 0.80
    version: str = "downside-beta-vol-v1"


POOL = PoolConfig()
STYLE = StyleConfig()


# ======================================================================
# 学校取数与数据检查
# ======================================================================


CALENDAR = "reference.market.trading_calendar"
UNIVERSE = "reference.stock.index_universe_daily"
BENCHMARK = "market.index.daily_bars"
CSI500 = "000905"
BARS = "market.stock.daily_bars"
ADJUSTMENTS = "market.stock.adjustment_factors"
FLOW = "market.stock.moneyflow_daily"
INCOME = "fundamental.csmar.income_statement"
SECURITIES = "reference.stock.securities"
INCOME_FIELDS = ("Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect",
                 "B001100000", "B002000101")


class PoolDataError(RuntimeError):
    """仅带安全错误编号；不输出服务地址或凭据。"""

    def __init__(self, code, diagnostics=None):
        super().__init__(code)
        self.diagnostics = diagnostics or {}


def symbol(value):
    text = str(value).strip()
    if not re.fullmatch(r"\d{6}", text):
        raise PoolDataError("INVALID_SYMBOL")
    return text


def frame_dates(frame, column):
    out = frame.copy()
    try:
        out[column] = pd.to_datetime(out[column], errors="raise").dt.date
    except (TypeError, ValueError):
        raise PoolDataError("INVALID_DATA_DATE") from None
    if out[column].isna().any():
        raise PoolDataError("INVALID_DATA_DATE")
    return out


def unique_rows(frame, keys):
    """完全相同的行可合并；冲突的唯一键不能悄悄保留最后一行。"""
    out = frame.drop_duplicates().copy()
    if out.duplicated(keys).any():
        raise PoolDataError("CONFLICTING_RESOURCE_KEYS")
    return out


class SchoolPoolData:
    def __init__(self, client, batch_size=80, budget_seconds=480):
        self.client = client
        self.batch_size = batch_size
        self.deadline = clock_time.monotonic() + budget_seconds
        self.issues = []
        self.requests = 0

    def _one(self, resource, fields, start=None, end=None, symbols=None):
        if clock_time.monotonic() >= self.deadline:
            raise PoolDataError("POOL_TIME_BUDGET_EXHAUSTED")
        self.requests += 1
        try:
            result = self.client.query(DataRequest(
                resource_id=resource, fields=tuple(fields), start_date=start,
                end_date=end, symbols=None if symbols is None else tuple(symbols)))
            # 迭代消费一次，避免read_all额外的本地聚合字节限制。
            frames = list(result.iter_batches())
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=fields)
        except DataClientError as exc:
            code = exc.error_info.code
            if code == "DATA_NOT_AVAILABLE":
                self.issues.append(f"{resource}:DATA_NOT_AVAILABLE:{start}:{end}")
                return pd.DataFrame(columns=fields)
            if code == "DATA_RESULT_TOO_LARGE":
                if symbols is not None and len(symbols) > 1:
                    mid = len(symbols) // 2
                    return pd.concat([self._one(resource, fields, start, end, symbols[:mid]),
                                      self._one(resource, fields, start, end, symbols[mid:])], ignore_index=True)
                if start is not None and end is not None and start < end:
                    mid = start + (end - start) // 2
                    return pd.concat([self._one(resource, fields, start, mid, symbols),
                                      self._one(resource, fields, mid + timedelta(days=1), end, symbols)], ignore_index=True)
            # 协议/字节超限可能关闭整个通道；不在未知连接状态上盲目重试。
            raise PoolDataError(code, {"resource": resource,
                "start": start.isoformat() if start else None,
                "end": end.isoformat() if end else None,
                "symbol_count": len(symbols) if symbols is not None else None,
                "request_count": self.requests}) from None

    def static(self, resource, fields, symbols=None):
        if symbols is not None and not symbols:
            return pd.DataFrame(columns=fields)
        return self._one(resource, fields, symbols=symbols)

    def dated(self, resource, fields, start, end, symbols=None):
        if symbols is not None and not symbols:
            return pd.DataFrame(columns=fields)
        frames = []
        cursor = start
        while cursor <= end:
            following = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
            upper = min(end, following - timedelta(days=1))
            batches = [None] if symbols is None else [symbols[i:i+self.batch_size]
                        for i in range(0, len(symbols), self.batch_size)]
            for batch in batches:
                frames.append(self._one(resource, fields, cursor, upper, batch))
            cursor = upper + timedelta(days=1)
        nonempty = [f for f in frames if not f.empty]
        return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=fields)

    def income(self, start, end):
        # 财报不支持symbols过滤；仅请求季度末，防止按月重复拉全市场财报。
        frames = []
        for year in range(start.year, end.year + 1):
            for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
                period = date(year, month, day)
                if start <= period <= end:
                    frames.append(self._one(INCOME, INCOME_FIELDS, period, period))
        nonempty = [f for f in frames if not f.empty]
        return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame(columns=INCOME_FIELDS)


# ======================================================================
# 共用数值工具、财报可见时间及每周风险分类
# ======================================================================


BEIJING = timezone(timedelta(hours=8))
LABELS = {
    "DEFENSIVE": "相对防御型",
    "STANDARD": "常规型",
    "HIGH_RISK": "高风险型",
}


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def percentiles(values):
    """中位秩：(平均名次-0.5)/样本数；相同值同分，全相同为0.5。"""
    valid = {s: number(v) for s, v in values.items() if number(v) is not None}
    if not valid:
        return {}
    series = pd.Series(valid, dtype=float)
    return ((series.rank(method="average") - 0.5) / len(series)).to_dict()


def change_strength(current, previous):
    denominator = abs(current) + abs(previous)
    return (current - previous) / denominator if denominator else 0.0


def _available_date(value):
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    try:
        stamp = pd.Timestamp(value)
        # 只有公告日期时，保守在次日零点后可用，不假定当天凌晨已公告。
        if len(str(value).strip()) == 10:
            return datetime.combine(stamp.date() + timedelta(days=1), time(), BEIJING)
        return stamp.to_pydatetime().replace(tzinfo=BEIJING) if stamp.tzinfo is None else stamp.to_pydatetime()
    except (ValueError, TypeError):
        return None


def _report_need(period):
    if period.month == 12:
        return [period]
    return [period, date(period.year-1, 12, 31), date(period.year-1, period.month, period.day)]


def _ttm(reports, period, field):
    needs = _report_need(period)
    missing = [f"REPORT_MISSING:{d.isoformat()}" for d in needs if d not in reports]
    if missing:
        return None, missing
    values = [number(reports[d].get(field)) for d in needs]
    if any(v is None for v in values):
        return None, [f"REPORT_FIELD_MISSING:{field}:{d}" for d, v in zip(needs, values) if v is None]
    return values[0] if len(values) == 1 else values[0] + values[1] - values[2], []


def growth_metrics(income, eligible, as_of, first_observed_at=None):
    """日期不全时只接受调用方提供的真实首次采集时间，绝不回填季末。"""
    if as_of.tzinfo is None or (first_observed_at is not None and first_observed_at.tzinfo is None):
        raise ValueError("财务截止点与首次采集时间必须带时区")
    as_of = as_of.astimezone(BEIJING)
    records = {s: {} for s in eligible}
    problems = {s: [] for s in eligible}
    for row in income.to_dict("records"):
        stock = str(row.get("Stkcd", "")).strip()
        if stock not in records or str(row.get("Typrep", "")).strip() != "A":
            continue
        try:
            period = pd.Timestamp(row["Accper"]).date()
        except (ValueError, TypeError, KeyError):
            problems[stock].append("REPORT_PERIOD_INVALID")
            continue
        if (period.month, period.day) not in ((3, 31), (6, 30), (9, 30), (12, 31)) or period >= as_of.date():
            continue
        available = _available_date(row.get("DeclareDate"))
        flag = str(row.get("IfCorrect", "")).strip().lower()
        corrected = flag not in ("", "none", "nan", "<na>", "0", "0.0", "n", "false", "否")
        basis = "DeclareDate"
        if corrected or available is None:
            if first_observed_at is None:
                problems[stock].append(f"REPORT_AVAILABLE_AT_MISSING:{period}")
                continue
            available = max(available, first_observed_at) if available else first_observed_at
            basis = "first_observed_at" if not corrected else "correction_first_observed_at"
        if available > as_of:
            continue
        entry = dict(row, available_at=available.isoformat(), availability_basis=basis)
        if period in records[stock]:
            old = records[stock][period]
            same = all(number(old.get(f)) == number(entry.get(f)) for f in ("B001100000", "B002000101"))
            if not same:
                # 字典唯一键无版本时间，不能自行推断哪一版应覆盖哪一版。
                problems[stock].append(f"REPORT_VERSION_CONFLICT:{period}")
                continue
        records[stock][period] = entry
    output = {}
    for stock, reports in records.items():
        if any(p.startswith("REPORT_VERSION_CONFLICT") for p in problems[stock]):
            output[stock] = {"issues": sorted(set(problems[stock])), "report_inputs": []}
            continue
        if not reports:
            output[stock] = {"issues": sorted(set(problems[stock])) or ["AVAILABLE_CONSOLIDATED_REPORT_MISSING"],
                             "report_inputs": []}
            continue
        current_period = max(reports)
        prior_period = date(current_period.year-1, current_period.month, current_period.day)
        values, errors = {}, []
        for name, field in (("revenue", "B001100000"), ("profit", "B002000101")):
            for suffix, period in (("ttm", current_period), ("prior_ttm", prior_period)):
                values[f"{name}_{suffix}"], errs = _ttm(reports, period, field)
                errors.extend(errs)
        needed = sorted(set(_report_need(current_period) + _report_need(prior_period)))
        errors.extend(p for p in problems[stock] if p.split(":")[-1] in {d.isoformat() for d in needed})
        trace = [{"period": d.isoformat(), "available_at": reports[d]["available_at"],
                  "availability_basis": reports[d]["availability_basis"]} for d in needed if d in reports]
        row = dict(values, report_period=current_period.isoformat(), report_inputs=trace, issues=sorted(set(errors)))
        if not errors:
            row["revenue_change"] = change_strength(values["revenue_ttm"], values["revenue_prior_ttm"])
            row["profit_change"] = change_strength(values["profit_ttm"], values["profit_prior_ttm"])
            positive, prior_positive = values["profit_ttm"] > 0, values["profit_prior_ttm"] > 0
            row["profit_status"] = ("持续盈利" if prior_positive else "扭亏为盈") if positive else (
                "转为非盈利" if prior_positive else "持续非盈利")
        # 历史无日期的行如未被用于计算，不把它们变成当前计算失败。
        output[stock] = row
    return output


def classify_styles(members, metrics, config=STYLE):
    """同一批有效成分股、两个中位秩。只对两项指标都完整的股票排名。"""
    valid = {s: metrics[s] for s in members if s in metrics and not metrics[s].get("issues")
             and number(metrics[s].get("downside_beta")) is not None
             and number(metrics[s].get("volatility")) is not None and metrics[s]["volatility"] >= 0}
    beta_rank = percentiles({s: r["downside_beta"] for s, r in valid.items()})
    vol_rank = percentiles({s: r["volatility"] for s, r in valid.items()})
    required = max(config.min_reference_count, math.ceil(len(members) * config.min_reference_fraction))
    result = {}
    for stock in members:
        raw = metrics.get(stock, {})
        issues = list(raw.get("issues", ()))
        if stock not in valid and not issues:
            issues.append("RISK_METRICS_MISSING")
        if len(valid) < required:
            issues.append("REFERENCE_COVERAGE_INSUFFICIENT")
        beta, vol = beta_rank.get(stock), vol_rank.get(stock)
        category = None
        if not issues:
            if max(beta, vol) <= config.defensive_percentile:
                category = "DEFENSIVE"
            elif max(beta, vol) >= config.high_risk_percentile:
                category = "HIGH_RISK"
            else:
                category = "STANDARD"
        result[stock] = dict(raw, symbol=stock, issues=issues, style=category,
            style_label=LABELS.get(category), data_status="DATA_PENDING" if issues else "READY",
            downside_beta_percentile=beta, volatility_percentile=vol, reference_count=len(valid),
            required_reference_count=required, eligible_count=len(members), rule_version=config.version)
    return result


def weekly_risk_metrics(bars, adjustments, benchmark, members, days, config):
    """days为周更前连续61个交易日。下跌日拟合带截距的市场回归斜率。"""
    if len(days) != config.vol_days + 1:
        raise PoolDataError("RISK_CALENDAR_HISTORY_INSUFFICIENT")
    def window(frame, keys):
        frame = frame_dates(frame, "trading_date")
        return unique_rows(frame[frame.trading_date <= days[-1]], keys)

    index = window(benchmark[benchmark.symbol == CSI500], ["trading_date"]).set_index("trading_date").reindex(days[1:])
    closes = pd.to_numeric(index.close, errors="coerce")
    previous = pd.to_numeric(index.pre_close, errors="coerce")
    valid_index = np.isfinite(closes) & np.isfinite(previous) & (closes > 0) & (previous > 0)
    index_returns = (closes / previous - 1).where(valid_index)
    down = index_returns[index_returns < 0]
    index_issue = None
    if not np.isfinite(index_returns).all():
        index_issue = "INDEX_RETURN_WINDOW_INCOMPLETE"
    elif len(down) < config.min_down_sessions:
        index_issue = "INDEX_DOWN_SESSIONS_INSUFFICIENT"
    elif down.max() - down.min() <= 1e-12:
        index_issue = "INDEX_DOWN_RETURN_VARIANCE_ZERO"

    bars = window(bars, ["symbol", "trading_date"])
    factors = window(adjustments, ["symbol", "trading_date"])
    def panel(frame, field):
        return frame.pivot(index="trading_date", columns="symbol", values=field).apply(pd.to_numeric, errors="coerce")
    close = panel(bars, "close").reindex(index=days, columns=members)
    amount = panel(bars, "amount").reindex(index=days, columns=members)
    adjustment = panel(factors, "adjustment_factor").reindex(columns=members)
    # 缺行时沿用此前已知因子。显式非法值中断因子序列，直至新的有效值。
    present = factors.assign(present=True).pivot(index="trading_date", columns="symbol", values="present")
    present = present.reindex(index=adjustment.index, columns=members).eq(True)
    invalid = present & ((adjustment <= 0) | ~np.isfinite(adjustment))
    adjustment = adjustment.mask(invalid, 0).reindex(sorted(set(days) | set(adjustment.index))).ffill().reindex(days)
    adjusted = (close * adjustment).where(np.isfinite(close) & (close > 0) & (adjustment > 0))
    returns = adjusted.pct_change(fill_method=None).iloc[1:]
    output = {}
    for stock in members:
        series = returns[stock]
        issues = [index_issue] if index_issue else []
        row = {"issues": issues, "down_sessions": len(down), "volatility": None, "downside_beta": None}
        output[stock] = row
        if not np.isfinite(series).all() or not (np.isfinite(amount[stock]) & (amount[stock] > 0)).all():
            issues.append("STOCK_RISK_WINDOW_INCOMPLETE")
            continue
        row["volatility"] = number(series.std(ddof=1) * math.sqrt(config.annual_sessions))
        if not index_issue:
            row["downside_beta"] = number(series.loc[down.index].cov(down) / down.var(ddof=1))
    return output


def select_research_universe(base_pool, event_candidates, eligible, limit=5):
    """新闻候选必须先由新闻模块审查；本接口仅检查域与去重，不伪装完成新闻识别。"""
    allowed, base = set(eligible), list(dict.fromkeys(base_pool))
    if not set(base).issubset(allowed):
        raise ValueError("基础池必须位于当前研究范围E中")
    candidates = list(dict.fromkeys(event_candidates))
    if len(candidates) > limit or not set(candidates).issubset(allowed) or set(base) & set(candidates):
        raise ValueError("事件候选须在E内、基础池外，去重后最多5只")
    return base + candidates


def classify_instrument(record, as_of, *, stock_universe_member=False):
    """先认证券类型，再看个股风格。不以低波、股票代码或名称推断红利。

    外部适配器须提供截止内的source、available_at、instrument_type。
    fund_style=DIVIDEND须来自已核对基金资料；dividend_qualified须来自可追溯分红规则。
    学校E的股票身份来自当时中证500成分快照；ETF不属于当前策略的新买范围。
    """
    if as_of.tzinfo is None:
        raise ValueError("证券类型截止点必须带时区")
    available = _available_date(record.get("available_at"))
    verified = bool(record.get("source")) and available is not None and available <= as_of
    kind = record.get("instrument_type") if verified else None
    issues = []
    if kind is not None and kind not in ("STOCK", "ETF"):
        issues.append("INSTRUMENT_TYPE_UNSUPPORTED")
        kind = None
    conflict = stock_universe_member and kind == "ETF"
    if conflict:
        issues.append("STOCK_UNIVERSE_INSTRUMENT_CONFLICT")
        kind = None
    elif stock_universe_member:
        kind = "STOCK"
    if kind is None and not issues:
        issues.append("INSTRUMENT_METADATA_NOT_VISIBLE_OR_MISSING")
    dividend = record.get("dividend_qualified") if verified and kind == "STOCK" else None
    if type(dividend) is not bool:
        dividend = None
    fund_style = record.get("fund_style") if verified and kind == "ETF" else None
    if kind == "ETF" and fund_style not in ("DIVIDEND", "OTHER"):
        issues.append("FUND_STYLE_EVIDENCE_MISSING")
    label = {"STOCK": "个股", "ETF": "ETF"}.get(kind)
    if kind == "ETF" and fund_style in ("DIVIDEND", "OTHER"):
        label = "红利ETF" if fund_style == "DIVIDEND" else "其他ETF"
    return {"instrument_type": kind, "instrument_label": label,
        "fund_style": fund_style if fund_style in ("DIVIDEND", "OTHER") else None,
        "dividend_status": ("CONFIRMED" if dividend else "NOT_QUALIFIED") if dividend is not None else "DATA_PENDING",
        "type_status": "READY" if not issues else "DATA_PENDING", "type_issues": issues,
        "scope_eligible": kind == "STOCK" and stock_universe_member,
        "instrument_evidence": {"identity_source": "point_in_time_csi500_snapshot" if stock_universe_member and not conflict else record.get("source"),
            "supplement_source": record.get("source") if verified else None,
            "available_at": available.isoformat() if verified else None},
        "risk_note": "红利和相对低波均不代表保本；缺少分红依据时不认定红利型"}


# ======================================================================
# 股池筛选、周更缓冲与新闻候选衔接
# ======================================================================


def _true(value):
    return str(value).strip().lower() in ("1", "1.0", "true")


def calendar_days(frame):
    frame = frame_dates(unique_rows(frame, ["exchange", "cal_date"]), "cal_date")
    return sorted(set(frame.loc[(frame.exchange == "SSE") & frame.is_open.map(_true), "cal_date"]))


def index_snapshot(frame, as_of, expected=500):
    dated = frame_dates(frame, "trading_date")
    dated = unique_rows(dated, ["symbol", "trading_date"])
    dated = dated[dated.trading_date <= as_of]
    if dated.empty:
        raise PoolDataError("INDEX_SNAPSHOT_MISSING")
    snapshot_date = max(dated.trading_date)
    latest = dated[dated.trading_date == snapshot_date]
    stocks = sorted(symbol(s) for s in latest.loc[latest.is_csi500.map(_true), "symbol"])
    if len(stocks) != expected:
        raise PoolDataError("INDEX_SNAPSHOT_INCOMPLETE")
    return stocks, snapshot_date


def _is_st_name(name):
    text = str(name or "").strip().upper()
    return ("ST" in text) or ("退" in text)


def eligible_members(members, securities, at, *, mainboard_only=POOL.mainboard_only, exclude_st=POOL.exclude_st):
    securities = unique_rows(securities, ["symbol"])
    by_symbol = {symbol(r["symbol"]): r for r in securities.to_dict("records")}
    prefixes = ("60", "00") if mainboard_only else ("60", "00", "30")
    valid, issues = [], {}
    for stock in members:
        if not stock.startswith(prefixes):
            issues[stock] = "NON_MAINBOARD_EXCLUDED"
            continue
        row = by_symbol.get(stock)
        if row is None:
            issues[stock] = "SECURITY_RECORD_MISSING"
            continue
        if exclude_st and _is_st_name(row.get("name")):
            issues[stock] = "ST_EXCLUDED"
            continue
        start = pd.to_datetime(row.get("listing_start_date"), errors="coerce")
        end = pd.to_datetime(row.get("listing_end_date"), errors="coerce")
        if pd.isna(start):
            issues[stock] = "LISTING_DATE_MISSING"
        elif start.date() > at or (not pd.isna(end) and end.date() < at):
            issues[stock] = "OUTSIDE_LISTING_PERIOD"
        else:
            valid.append(stock)
    return valid, issues


def market_metrics(bars, adjustments, moneyflow, members, sessions, as_of, pool=POOL, style=STYLE, fundamentals=None):
    """按真实日历定位；不压缩停牌/缺口，不用未来复权因子向后填过去。

    按 A12 口径使用 MA60 趋势门槛（受 pool.enable_trend_filter 控制）、
    可选基本面高质量豁免（ROE/CFOA 均达分位门槛）与不足 target_size 时按 ROE 补齐。
    """
    days = [d for d in sessions if d <= as_of]
    required = days[-pool.history_days:]
    ma_days = pool.trend_ma_days
    slope_days = pool.trend_slope_days
    min_trend_days = ma_days + slope_days
    bars = frame_dates(unique_rows(bars, ["symbol", "trading_date"]), "trading_date")
    adjustments = frame_dates(unique_rows(adjustments, ["symbol", "trading_date"]), "trading_date")
    moneyflow = frame_dates(unique_rows(moneyflow, ["symbol", "trading_date"]), "trading_date")
    bars_by_sym = {
        sym: grp.set_index("trading_date")
        for sym, grp in bars[bars.trading_date <= as_of].groupby("symbol", sort=False)
    }
    adj_by_sym = {
        sym: grp.set_index("trading_date")
        for sym, grp in adjustments[adjustments.trading_date <= as_of].groupby("symbol", sort=False)
    }
    flow_by_sym = {
        sym: grp.set_index("trading_date")
        for sym, grp in moneyflow[moneyflow.trading_date <= as_of].groupby("symbol", sort=False)
    }
    empty_bars = pd.DataFrame(columns=bars.columns)
    empty_adj = pd.DataFrame(columns=adjustments.columns)
    empty_flow = pd.DataFrame(columns=moneyflow.columns)

    roe_map, cfoa_map = {}, {}
    if fundamentals is not None and not fundamentals.empty:
        for stock in members:
            if stock in fundamentals.index:
                row = fundamentals.loc[stock]
                rv = number(row.get("roe_clean")) if hasattr(row, "get") else None
                cv = number(row.get("cfoa")) if hasattr(row, "get") else None
                if rv is not None:
                    roe_map[stock] = rv
                if cv is not None:
                    cfoa_map[stock] = cv
    roe_cut = (float(pd.Series(list(roe_map.values())).quantile(pool.quality_exempt_quantile))
               if len(roe_map) >= 30 else 3.0)
    cfoa_cut = (float(pd.Series(list(cfoa_map.values())).quantile(pool.quality_exempt_quantile))
                if len(cfoa_map) >= 30 else 0.0)

    result = {}
    for stock in members:
        record = {"symbol": stock, "status": "DATA_PENDING", "issues": []}
        result[stock] = record
        if len(required) < max(pool.history_days, min_trend_days):
            record["issues"] = ["CALENDAR_HISTORY_INSUFFICIENT"]
            continue
        group = bars_by_sym.get(stock, empty_bars)
        prices = pd.to_numeric(group.reindex(required).close, errors="coerce")
        factor_rows = adj_by_sym.get(stock, empty_adj)
        # 把窗口前已有的因子也放入索引后前向填充；绝不bfill。
        union = sorted(set(required) | set(factor_rows.index))
        factors = pd.to_numeric(factor_rows.adjustment_factor.reindex(union), errors="coerce").ffill().reindex(required)
        recent_prices, recent_factors = prices.iloc[-style.vol_days-1:], factors.iloc[-style.vol_days-1:]
        if (np.isfinite(recent_prices) & (recent_prices > 0) & np.isfinite(recent_factors) & (recent_factors > 0)).all():
            returns = (recent_prices * recent_factors).pct_change(fill_method=None).dropna()
            if len(returns) == style.vol_days:
                record["volatility"] = float(returns.std(ddof=1) * math.sqrt(style.annual_sessions))
        if not (np.isfinite(prices) & (prices > 0)).all():
            record["issues"].append("EXACT_PRICE_WINDOW_INCOMPLETE")
        if not (np.isfinite(factors) & (factors > 0)).all():
            record["issues"].append("CAUSAL_ADJUSTMENT_WINDOW_INCOMPLETE")
        if record["issues"]:
            continue
        px = prices * factors
        c_now = float(px.iloc[-1])
        ma_now = float(px.iloc[-ma_days:].mean())
        ma_prev = float(px.iloc[-min_trend_days:-slope_days].mean())
        record["close"] = float(prices.iloc[-1])
        record["ma60"] = ma_now
        record["ma60_5_sessions_ago"] = ma_prev
        record["momentum_60d"] = float(c_now / px.iloc[-61] - 1)
        record["ret_20d"] = float(c_now / px.iloc[-21] - 1)
        if pool.enable_trend_filter:
            record["trend_passed"] = bool(
                c_now >= ma_now * pool.trend_price_ratio
                and ma_now >= ma_prev * pool.trend_slope_ratio
            )
        else:
            record["trend_passed"] = True
        roe_v = roe_map.get(stock)
        cfoa_v = cfoa_map.get(stock)
        quality_exempt = bool(
            roe_v is not None and cfoa_v is not None
            and roe_v >= max(roe_cut, pool.quality_exempt_min_roe)
            and cfoa_v >= max(cfoa_cut, pool.quality_exempt_min_cfoa)
        )
        record["quality_exempt"] = quality_exempt
        window = required[-pool.flow_days:]
        amounts = pd.to_numeric(group.reindex(window).amount, errors="coerce")
        flows = flow_by_sym.get(stock, empty_flow)
        flows = pd.to_numeric(flows.reindex(window).net_mf_amount, errors="coerce")
        valid = np.isfinite(flows) & np.isfinite(amounts) & (amounts >= 0)
        record["flow_observations"] = int(valid.sum())
        record["median_amount_20d"] = number(amounts.median())
        record["active_sessions_20d"] = int((amounts > 0).sum())
        if not (record["trend_passed"] or quality_exempt):
            if valid.all() and amounts.sum() > 0:
                record["money_flow_ratio_native"] = float(flows.sum() * pool.flow_unit_scale / amounts.sum())
            record["status"] = "TREND_REJECTED"
        elif not valid.all() or amounts.sum() <= 0:
            record["issues"].append("EXACT_FLOW_WINDOW_INCOMPLETE")
        else:
            record["money_flow_ratio_native"] = float(flows.sum() * pool.flow_unit_scale / amounts.sum())
            record["status"] = "READY"

    # A12 补齐规则：当 READY 数量不足 target_size 且存在基本面 ROE 时，从有完整资金流的 TREND_REJECTED 按 ROE 降序补齐。
    ready_list = [s for s, r in result.items() if r["status"] == "READY"]
    if len(ready_list) < pool.target_size and roe_map:
        rejected = [
            s for s, r in result.items()
            if r["status"] == "TREND_REJECTED" and "money_flow_ratio_native" in r
        ]
        rejected.sort(key=lambda s: (-(roe_map.get(s, -999.0)), s))
        need = pool.target_size - len(ready_list)
        for s in rejected[:need]:
            result[s]["status"] = "READY"
            result[s]["roe_backfilled"] = True

    ready = {s: r for s, r in result.items() if r["status"] == "READY"}
    momentum = percentiles({s: r["momentum_60d"] for s, r in ready.items()})
    flow = percentiles({s: r["money_flow_ratio_native"] for s, r in ready.items()})
    ordered = sorted(ready, key=lambda s: (-(momentum[s] + flow[s]) / 2, s))
    for rank, stock in enumerate(ordered, 1):
        result[stock].update(score=(momentum[stock] + flow[stock]) / 2, rank=rank)
    return result


def select_pool(metrics, eligible, old_pool=(), config=POOL):
    """真实不合格退出；取数缺失只保留原身份，不能获得正常得分或新入选。"""
    allowed = set(eligible)
    ordered = sorted((s for s, r in metrics.items() if r["status"] == "READY"), key=lambda s: metrics[s]["rank"])
    retained = []
    for stock in dict.fromkeys(old_pool):
        if stock not in allowed:
            continue
        row = metrics.get(stock, {"status": "DATA_PENDING"})
        if row["status"] == "DATA_PENDING" or (row["status"] == "READY" and row["rank"] <= config.buffer_rank):
            retained.append(stock)
    if len(retained) > config.target_size:
        raise ValueError("旧池超过目标容量，必须先明确迁移规则")
    base = (retained + [s for s in ordered if s not in retained])[:config.target_size]
    reserve = [s for s in ordered if s not in base][:config.reserve_size]
    return base, reserve


def _weekly_anchors(sessions, trading_date, count):
    # 当前周及此前周的第一个真实交易日，不把周一休市误作跳过调仓。
    weeks = {}
    for day in sessions:
        if day <= trading_date:
            week = day - timedelta(days=day.weekday())
            weeks.setdefault(week, day)
    return sorted(weeks.values())[-count:]


def build_classified_pool(client, trading_date, data_cutoff, *, pool=POOL, style=STYLE,
                          event_candidates=(), first_observed_at=None, fundamentals=None,
                          fundamentals_loader=None, include_high=False,
                          benchmark_history_days=None, panels_out=None):
    """返回可复用的E、W、替补、W+C、分类及逐项原因。只取数，不调用LLM。"""
    if data_cutoff.tzinfo is None:
        raise ValueError("数据截止点必须带时区")
    cutoff = min(data_cutoff.astimezone(BEIJING), datetime.combine(trading_date, time(), BEIJING))
    reader = SchoolPoolData(client, batch_size=pool.symbol_batch)
    calendar = reader.static(CALENDAR, ("exchange", "cal_date", "is_open"))
    sessions = calendar_days(calendar)
    closed = [d for d in sessions if d < min(trading_date, cutoff.date())]
    if not closed:
        raise PoolDataError("CLOSED_SESSION_MISSING")
    current = closed[-1]
    decision_date = min(trading_date, cutoff.date())
    anchors = _weekly_anchors(sessions, decision_date, pool.replay_weeks)
    # 每个周更只能用该周首个交易日之前的完整行情。
    anchor_ends = [(a, max((d for d in sessions if d < a), default=None)) for a in anchors]
    anchor_ends = [(a, end) for a, end in anchor_ends if end is not None and end <= current]
    if not anchor_ends:
        raise PoolDataError("WEEKLY_ANCHOR_MISSING")
    first_end = anchor_ends[0][1]
    past = [d for d in sessions if d <= first_end]
    if len(past) < pool.history_days:
        raise PoolDataError("CALENDAR_HISTORY_INSUFFICIENT")
    start = past[-pool.history_days]
    index_start = first_end - timedelta(days=90)
    universe_frame = reader.dated(UNIVERSE, ("symbol", "trading_date", "is_csi500"), index_start, current)
    snapshots = {}
    for end in sorted(set([current] + [e for _, e in anchor_ends])):
        snapshots[end] = index_snapshot(universe_frame, end, pool.expected_members)
    all_members = sorted(set(s for members, _ in snapshots.values() for s in members))
    if fundamentals is None and callable(fundamentals_loader):
        fundamentals = fundamentals_loader(all_members)
    securities = reader.static(SECURITIES, ("symbol", "name", "listing_start_date", "listing_end_date"), all_members)
    if include_high:
        try:
            bars = reader.dated(BARS, ("symbol", "trading_date", "open", "high", "close", "amount"), start, current, all_members)
        except (KeyError, PoolDataError):
            try:
                bars = reader.dated(BARS, ("symbol", "trading_date", "high", "close", "amount"), start, current, all_members)
            except (KeyError, PoolDataError):
                reader.issues.append("DAILY_BARS_HIGH_UNAVAILABLE_FALLBACK_CLOSE")
                bars = reader.dated(BARS, ("symbol", "trading_date", "close", "amount"), start, current, all_members)
    else:
        bars = reader.dated(BARS, ("symbol", "trading_date", "close", "amount"), start, current, all_members)
    factors = reader.dated(ADJUSTMENTS, ("symbol", "trading_date", "adjustment_factor"), start, current, all_members)
    flows = reader.dated(FLOW, ("symbol", "trading_date", "net_mf_amount"), start, current, all_members)
    base, reserve, replay = [], [], []
    weekly_metrics = {}
    for anchor, end in anchor_ends:
        members, snapshot_date = snapshots[end]
        eligible, rejected = eligible_members(
            members, securities, anchor,
            mainboard_only=pool.mainboard_only, exclude_st=pool.exclude_st,
        )
        weekly_metrics = market_metrics(
            bars, factors, flows, eligible, sessions, end, pool, style, fundamentals=fundamentals,
        )
        base, reserve = select_pool(weekly_metrics, eligible, base, pool)
        replay.append({"decision_date": anchor.isoformat(), "price_date": end.isoformat(),
                       "snapshot_date": snapshot_date.isoformat(), "size": len(base),
                       "eligibility_issue_count": len(rejected)})
    members, snapshot_date = snapshots[current]
    eligible, eligibility_issues = eligible_members(
        members, securities, trading_date,
        mainboard_only=pool.mainboard_only, exclude_st=pool.exclude_st,
    )
    # 周中成分/上市资格改变时，从W和替补中移除。离池的已有持仓仍由账户模块管理。
    base = [s for s in base if s in set(eligible)]
    reserve = [s for s in reserve if s in set(eligible)]
    research = select_research_universe(base, event_candidates, eligible)
    current_metrics = market_metrics(
        bars, factors, flows, eligible, sessions, current, pool, style, fundamentals=fundamentals,
    )
    anchor, risk_end = anchor_ends[-1]
    anchor_members, risk_snapshot = snapshots[risk_end]
    risk_days = [d for d in sessions if d <= risk_end][-style.vol_days-1:]
    bench_start = risk_days[1]
    bench_end = risk_end
    if benchmark_history_days:
        bench_sessions = [d for d in sessions if d <= current][-benchmark_history_days:]
        if bench_sessions:
            bench_start = min(bench_start, bench_sessions[0])
            bench_end = max(bench_end, bench_sessions[-1])
    benchmark = reader.dated(BENCHMARK, ("symbol", "trading_date", "close", "pre_close"),
                             bench_start, bench_end, [CSI500])
    risk = weekly_risk_metrics(bars, factors, benchmark, anchor_members, risk_days, style)
    anchor_eligible, rejected = eligible_members(
        anchor_members, securities, anchor,
        mainboard_only=pool.mainboard_only, exclude_st=pool.exclude_st,
    )
    for stock, reason in rejected.items():
        risk[stock]["issues"].append(reason)
    # 参照分位与 80% 覆盖门槛须以合格研究范围（剔除非主板与 ST 后）为分母，
    # 避免中证 500 中约 140 只创业板/科创板导致 356/500=71.2% < 80% 而将全部主板标的误标为 DATA_PENDING。
    weekly_styles = classify_styles(anchor_eligible, risk, style)
    ref_count_eff = next((v["reference_count"] for v in weekly_styles.values()), 0)
    req_ref_eff = max(style.min_reference_count, math.ceil(len(anchor_eligible) * style.min_reference_fraction))
    security_records = {r["symbol"]: r for r in securities.to_dict("records")}
    classifications = {}
    for stock in members:
        if stock in weekly_styles:
            row = weekly_styles[stock].copy()
        elif stock in rejected:
            raw = risk.get(stock, {})
            row = dict(
                raw,
                symbol=stock,
                style=None,
                style_label=None,
                data_status="DATA_PENDING",
                downside_beta_percentile=None,
                volatility_percentile=None,
                reference_count=ref_count_eff,
                required_reference_count=req_ref_eff,
                eligible_count=len(anchor_eligible),
                issues=sorted(set(raw.get("issues", ()))),
                rule_version=style.version,
            )
        else:
            row = dict(symbol=stock, style=None, style_label=None, data_status="DATA_PENDING",
                       issues=["NEW_MEMBER_AWAITING_WEEKLY_CLASSIFICATION"], rule_version=style.version)
        if stock in eligibility_issues:
            row.update(style=None, style_label=None, data_status="DATA_PENDING",
                       issues=sorted(set(row["issues"] + [eligibility_issues[stock]])))
        security = security_records.get(stock, {})
        row.update(classify_instrument(security, cutoff, stock_universe_member=True))
        row.update(name=str(security.get("name", "")), scope_eligible=stock in eligible,
                   price_date=risk_end.isoformat(), snapshot_date=risk_snapshot.isoformat(),
                   as_of=anchor.isoformat())
        classifications[stock] = row
    if panels_out is not None:
        panels_out.update({
            "bars": bars,
            "adjustments": factors,
            "flows": flows,
            "benchmark": benchmark,
            "sessions": sessions,
            "anchor_ends": anchor_ends,
            "current_date": current,
            "risk_end": risk_end,
            "securities": securities,
            "fundamentals": fundamentals,
        })
    weekly_anchor_date = anchor.isoformat()
    is_weekly_rebalance_day = (decision_date == anchor)
    return {"schema_version": "classified-pool-v3", "style_price_date": risk_end.isoformat(),
            "style_snapshot_date": risk_snapshot.isoformat(), "style_benchmark": CSI500, "trading_date": trading_date.isoformat(),
            "data_cutoff": cutoff.isoformat(), "price_date": current.isoformat(),
            "snapshot_date": snapshot_date.isoformat(),
            "weekly_anchor_date": weekly_anchor_date,
            "is_weekly_rebalance_day": is_weekly_rebalance_day,
            "eligible": eligible,
            "base_pool": base, "reserve_pool": reserve, "event_candidates": list(event_candidates),
            "daily_research_universe": research, "classifications": classifications,
            "pool_metrics": weekly_metrics, "current_metrics": current_metrics,
            "eligibility_issues": eligibility_issues, "weekly_replay": replay,
            "replay_mode": "bounded_weekly_reconstruction", "replay_weeks": pool.replay_weeks,
            "data_issues": reader.issues, "request_count": reader.requests,
            "parameters": {"pool": asdict(pool), "style": asdict(style), "calibrated": False},
            "price_method": "close_times_adjustment_factor_verified_on_live_ex_dates",
            "flow_unit_verified": True,
            "instrument_scope": "CSI500_STOCKS_ONLY",
            "etf_new_positions_allowed": False,
            "dividend_data_status": "DATA_PENDING_NO_AUTHORIZED_DIVIDEND_SOURCE",
            "category_limits_applied": False,
            "automatic_orders_sent": False}


def attach_event_candidates(result, candidates):
    """新闻后置补入C：直接复用E范围的每周分类。"""
    out = dict(result)
    out["daily_research_universe"] = select_research_universe(result["base_pool"], candidates, result["eligible"])
    out["event_candidates"] = list(dict.fromkeys(candidates))
    return out
