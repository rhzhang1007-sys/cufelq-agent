"""聚宽平台适配。由 build_joinquant_portfolio.py 与三份业务源码合并。"""
from jqdata import *
import math
import numpy as np
import pandas as pd
from datetime import timedelta

JQ_INDEX = "000905.XSHG"
BATCH_SIZE = 40
FLOW_TO_YUAN = 10000.
ROE_QUARTERS = 8
ROE_MIN = 6
TRADE_TIME = "open"
# 费用和滑点使用聚宽引擎模型，订单前保留少量空间；实际费用和拒单以平台为准。
BUY_COST_BUFFER = .002
MIN_FEE_RESERVE = 5.


def jq_bars(codes, days, fields):
    parts = []
    for offset in range(0, len(codes), BATCH_SIZE):
        part = get_price(codes[offset:offset+BATCH_SIZE], start_date=days[0], end_date=days[-1],
                         frequency="daily", fields=fields, skip_paused=False, fq="pre", panel=False)
        if part is not None and not part.empty:
            if "time" not in part and isinstance(part.index, pd.DatetimeIndex):
                part = part.rename_axis("time").reset_index()
            if "code" not in part and len(codes[offset:offset+BATCH_SIZE]) == 1:
                part = part.assign(code=codes[offset])
            parts.append(part)
    columns = ["trading_date", "symbol"] + fields
    if not parts:
        return pd.DataFrame(columns=columns)
    frame = pd.concat(parts, ignore_index=True).rename(columns={"time": "trading_date", "code": "symbol"})
    frame = frame_dates(frame[columns], "trading_date")
    return unique_rows(frame[frame.trading_date.isin(days)], ["symbol", "trading_date"])


def jq_flow(codes, days):
    parts = []
    for offset in range(0, len(codes), BATCH_SIZE):
        block = get_money_flow(codes[offset:offset+BATCH_SIZE], start_date=days[0], end_date=days[-1],
                               fields=["date", "sec_code", "net_amount_main"])
        if block is not None and not block.empty:
            parts.append(block)
    if not parts:
        return pd.DataFrame(columns=["symbol", "trading_date", "net_mf_amount"])
    frame = pd.concat(parts, ignore_index=True).rename(columns={"date": "trading_date", "sec_code": "symbol"})
    frame = frame_dates(frame, "trading_date")
    frame["net_mf_amount"] = pd.to_numeric(frame.net_amount_main, errors="coerce") * FLOW_TO_YUAN
    return unique_rows(frame[frame.trading_date.isin(days)], ["symbol", "trading_date"])


def index_prices(days):
    data = jq_bars([JQ_INDEX], days, ["close"])
    return pd.to_numeric(data.set_index("trading_date").close, errors="coerce").reindex(days)


def constituents(day):
    members = sorted(set(get_index_stocks(JQ_INDEX, date=day)))
    if len(members) != POOL.expected_members:
        raise PoolDataError("INDEX_SNAPSHOT_INCOMPLETE")
    return members


def weekly_pool(days, today):
    anchors = _weekly_anchors(days + [today], today, POOL.replay_weeks)
    cache = g.week_cache
    base = []
    for anchor in anchors:
        if anchor not in cache:
            history = [d for d in days if d < anchor][-POOL.history_days:]
            if len(history) < POOL.history_days:
                raise PoolDataError("CALENDAR_HISTORY_INSUFFICIENT")
            members = constituents(history[-1])
            bars = jq_bars(members, history, ["close", "money"]).rename(columns={"money": "amount"})
            # 聚宽前复权日线已完成复权，沿用股池统一函数时使用单位乘数。
            adjustments = bars[["symbol", "trading_date"]].assign(adjustment_factor=1.)
            flows = jq_flow(members, history[-POOL.flow_days:])
            metrics = market_metrics(bars, adjustments, flows, members, history, history[-1])
            entry = {"members": members, "metrics": metrics}
            if anchor == anchors[-1]:
                px = index_prices(history)
                benchmark = pd.DataFrame({"symbol": CSI500, "trading_date": history,
                                          "close": px.values, "pre_close": px.shift().values})
                risk = weekly_risk_metrics(bars, adjustments, benchmark, members, history[-STYLE.vol_days-1:], STYLE)
                entry["styles"] = {s: r["style"] for s, r in classify_styles(members, risk).items()}
            cache[anchor] = entry
        entry = cache[anchor]
        base, reserve = select_pool(entry["metrics"], entry["members"], base)
    g.week_cache = {a: cache[a] for a in anchors}
    # 无一只具备有效排名、且有股票因数据缺失待补时，不能借空排名触发普遍退出。
    states = {r["status"] for r in entry["metrics"].values()}
    pool_known = "READY" in states or states == {"TREND_REJECTED"}
    return base, entry["styles"], anchors[-1], pool_known


def jq_roe(codes, end):
    fields = [income.statDate, income.pubDate, income.np_parent_company_owners, balance.equities_parent_company_owners]
    frame = get_history_fundamentals(codes, fields, watch_date=end, count=ROE_QUARTERS, interval="1q")
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    frame = frame.copy()
    if "pubDate" in frame:
        frame = frame[pd.to_datetime(frame.pubDate, errors="coerce") <= pd.Timestamp(end)]
    frame = unique_rows(frame, ["code", "statDate"])
    equity = pd.to_numeric(frame.equities_parent_company_owners, errors="coerce")
    profit = pd.to_numeric(frame.np_parent_company_owners, errors="coerce")
    ratios = (profit / equity.where(equity > 0)).replace([np.inf, -np.inf], np.nan)
    by_stock = ratios.groupby(frame.code)
    return -by_stock.std().where(by_stock.count() >= ROE_MIN).dropna()


def jq_scores(codes, history):
    if not codes:
        return {}
    bars = jq_bars(codes, history, ["open", "high", "low", "close", "money"])
    def panel(field):
        return bars.pivot(index="trading_date", columns="symbol", values=field).reindex(index=history, columns=codes)
    active = panel("money") > 0
    close = panel("close").where(active)
    flows = jq_flow(codes, history[-WINDOW:])
    large = flows.pivot(index="trading_date", columns="symbol", values="net_mf_amount").reindex(columns=codes)
    raw = {"P1_ideal_reversal": factor_p1_ideal_reversal(large, close),
           "P4_overnight_intraday": factor_p4_overnight_intraday(panel("open").where(active), close),
           "P2_ideal_amplitude": factor_p2_ideal_amplitude(panel("high"), panel("low"), close),
           "F2_roe_stability": jq_roe(codes, history[-1]),
           "SZ_mom60": factor_sz_mom60(close, MOM_LONG + 1),
           "L_lowvol": factor_l_lowvol(close)}
    log.info("FACTOR_COVERAGE %s" % {name: int(series.notna().sum()) for name, series in raw.items()})
    score = make_score(raw)
    return {s: float(v) for s, v in score.items() if np.isfinite(v) and active[s].iloc[-1]}


def jq_account(context, codes):
    positions = context.portfolio.positions
    holdings = {s: p for s, p in positions.items() if p.total_amount > 0}
    quotes = get_current_data()
    net = float(context.portfolio.total_value)
    if not math.isfinite(net) or net <= 0:
        raise ValueError("ACCOUNT_VALUE_INVALID")
    prices, weights, locked, buyable = {}, {}, {}, set()
    for s in set(codes) | set(holdings):
        q = quotes[s]
        price = number(q.last_price)
        if price and price > 0 and not q.paused:
            prices[s] = price
            if not q.is_st and price < q.high_limit:
                buyable.add(s)
        if s in holdings:
            p = holdings[s]
            value = number(p.value)
            if value is None or value <= 0:
                raise ValueError("POSITION_VALUE_MISSING " + s)
            weights[s] = value / net
            available = min(p.total_amount, max(0, p.closeable_amount))
            sellable = s in prices and price > q.low_limit
            locked[s] = weights[s] * (1 - available / p.total_amount) if sellable else weights[s]
    return holdings, prices, weights, locked, buyable


def jq_lot(stock, qty, selling_all=False):
    if qty <= 0:
        return 0
    if selling_all:
        return int(qty)
    if stock.startswith(("688", "689")):
        return int(qty) if qty >= 200 else 0
    return int(qty // 100) * 100


def execute_daily(context, plan):
    regime, scores, members, scope, styles, industries = plan
    net = context.portfolio.total_value
    holdings, prices, current, locked, buyable = jq_account(context, scope)
    previous = g.previous_regime
    tightened = bool(regime and previous and MARKET_BUDGET[regime] < MARKET_BUDGET[previous])
    targets, reasons = build_targets(regime, scores, members, scope, styles, industries, current, locked,
                                     buyable, tightened=tightened)
    g.last_styles = styles
    if regime:
        g.previous_regime = regime
    if get_open_orders():
        log.info("HOLD_OPEN_ORDERS")
        return
    for s, pos in holdings.items():
        if s not in prices or targets[s] >= current[s] - 1e-10:
            continue
        desired = int(targets[s]*net/prices[s])
        qty = min(pos.total_amount-desired, pos.closeable_amount)
        qty = jq_lot(s, qty, qty == pos.total_amount)
        if qty > 0:
            result = order(s, -qty, style=LimitOrderStyle(prices[s]))
            log.info("SELL %s %d %s filled=%s" % (s, qty, reasons[s], getattr(result, "filled", 0)))
    # 逐单预留买入金额。未完成卖出、拒单及部分成交均由账户的实际持仓继续占用预算。
    holdings, prices, actual, _, buyable = jq_account(context, scope)
    pending = {o.security for o in get_open_orders().values()}
    if regime is None:
        log.info("DATA_PENDING targets=%s reasons=%s" % (targets, reasons))
        return
    net = context.portfolio.total_value
    reserved = dict(actual)
    cash = float(context.portfolio.available_cash)
    for s, target in targets.items():
        weight = reserved.get(s, 0.)
        if s in pending or s not in buyable or target <= weight or (not weight and sum(w > 0 for w in reserved.values()) >= MAX_NAMES):
            continue
        room, _ = allocation_room(s, reserved, styles, industries, regime)
        funds = min((target-weight)*net, room*net, (cash-MIN_FEE_RESERVE)/(1+BUY_COST_BUFFER))
        qty = jq_lot(s, funds / prices[s])
        if qty <= 0:
            continue
        result = order(s, qty, style=LimitOrderStyle(prices[s]))
        log.info("BUY %s %d %s filled=%s" % (s, qty, reasons[s], getattr(result, "filled", 0)))
        if result is not None:
            value = prices[s]*qty
            reserved[s] = weight + value/net
            cash -= value*(1+BUY_COST_BUFFER) + MIN_FEE_RESERVE
    record(target_equity=sum(targets.values()), actual_equity=sum(p.value for p in
           context.portfolio.positions.values()) / context.portfolio.total_value)
    log.info("REGIME=%s scores=%d targets=%s reasons=%s" % (regime, len(scores), targets, reasons))


def initialize(context):
    set_benchmark(JQ_INDEX)
    set_option("use_real_price", True)
    set_option("avoid_future_data", True)
    g.week_cache = {}
    g.last_decision_day = None
    g.previous_regime = None
    g.last_styles = {}
    run_daily(rebalance_daily, time=TRADE_TIME, reference_security=JQ_INDEX)


def rebalance_daily(context):
    today, end = context.current_dt.date(), context.previous_date
    if g.last_decision_day == today:
        return
    days = [pd.Timestamp(d).date() for d in get_trade_days(end_date=end, count=POOL.history_days+7*POOL.replay_weeks)]
    if not days or days[-1] != end:
        raise PoolDataError("PREVIOUS_CLOSED_SESSION_MISSING")
    try:
        base, styles, anchor, pool_known = weekly_pool(days, today)
        members = set(constituents(today))
    except PoolDataError as exc:
        log.info("POOL_DATA_PENDING %s: %s" % (end, exc))
        return
    base = [s for s in base if s in members]
    scope = select_research_universe(base, [], members)
    index = index_prices(days)
    regime = market_regime(index, max(d for d in days if d < anchor))
    scores = jq_scores(scope, days[-max(MOM_LONG+1, WINDOW+1):])
    if not pool_known or (scope and not scores):
        log.info("RANKING_DATA_PENDING: preserve positions and handle mandatory exits")
        regime = None
    codes = sorted(set(scope) | set(context.portfolio.positions))
    meta = get_industry(codes, date=end) if codes else {}
    industries = {s: ((meta.get(s) or {}).get("sw_l1") or {}).get("industry_code") for s in codes}
    # 离开中证500的持仓保留在退出清单。
    styles = {s: style for s, style in styles.items() if s in members}
    log.info("CSI500=%d W=%d styles_ready=%d date=%s" % (len(members), len(scope),
             sum(style is not None for style in styles.values()), end))
    g.last_decision_day = today
    execute_daily(context, (regime, scores, members, scope, styles, industries))


def after_trading_end(context):
    """收盘核对实际持仓和每笔订单的最终成交数量。"""
    nav = context.portfolio.total_value
    exposure = {name: 0. for name in list(LABELS) + ["PENDING"]}
    for stock, position in context.portfolio.positions.items():
        exposure[g.last_styles.get(stock) or "PENDING"] += position.value / nav
    record(defensive=exposure["DEFENSIVE"], standard=exposure["STANDARD"],
           high_risk=exposure["HIGH_RISK"], pending_weight=exposure["PENDING"],
           cash_weight=context.portfolio.available_cash/nav)
    for result in get_orders().values():
        log.info("ORDER_RESULT %s amount=%s filled=%s status=%s" %
                 (result.security, result.amount, result.filled, result.status))
