# -*- coding: utf-8 -*-
"""中证500 组合状态、连续预算与统一风控决策（按 A12 V11 拆分并修正平台适配问题）。

权重均以账户总资产为分母，返回完整目标组合与逐股原因。
所有函数均为无状态纯函数（不依赖聚宽全局变量 g），可直接被课程 Agent 的
prepare_daily / initialize_execution / on_market_update 复用。
"""
from __future__ import annotations

import math
import pandas as pd

# ======================================================================
# 一、A12 组合与风控参数（研究试验值，单一来源）
# ======================================================================

PORTFOLIO_VERSION = "v11-a12-portfolio"

ENABLE_DOWN_65 = True
ENABLE_UP_ATTACK = True
UP_TREND_MOVE = 0.02
UP_HOLD_MEMORY = True

ENABLE_CONTINUOUS_BUDGET = True
POS_MODE = "VOL_TARGET"  # "VOL_TARGET" | "DEV_LINEAR" | "FIXED"
VOL_TARGET = 0.18
VOL_LOOKBACK = 60
VOL_MIN_VOL = 0.10
VOL_FLOOR = 0.40
VOL_TREND_BRAKE_DEV = 0.97
VOL_TREND_BRAKE_CAP = 0.60
FIXED_POS = 0.95
ANNUAL_SESSIONS = 252

CONT_POS_BASE = 0.85
CONT_POS_SLOPE = 2.50
CONT_POS_MIN = 0.35
CONT_POS_MAX = 0.98
BUDGET_TIGHTEN_GAP = 0.03

ENABLE_INDEX_OVERHEAT_CAP = True
INDEX_OVERHEAT_60D = 0.20
INDEX_OVERHEAT_CAP = 0.80
INDEX_OVERHEAT_60D_HARD = 0.35
INDEX_OVERHEAT_CAP_HARD = 0.65

ENABLE_PORTFOLIO_DD_GUARD = True
DD_PEAK_WINDOW = 120
PORTFOLIO_DD_SOFT = 0.10
PORTFOLIO_DD_SOFT_CAP = 0.75
PORTFOLIO_DD_HARD = 0.15
PORTFOLIO_DD_HARD_CAP = 0.60

ENABLE_ATTACK_CONSTRAINTS = False
RAISE_STANDARD_CAP_TO_BUDGET = False
ATTACK_MAX_NAMES = 8
ATTACK_STOCK_CAP = 0.20
ATTACK_INDUSTRY_CAP = 0.50
ATTACK_OVERHEAT_5D = 0.25
ATTACK_CATEGORY_CAP = {"DEFENSIVE": 0.95, "STANDARD": 0.95, "HIGH_RISK": 0.75}

DOWN_BUDGET = 0.65 if ENABLE_DOWN_65 else 0.55
MARKET_BUDGET = {"UP": 0.95, "FLAT": 0.85, "DOWN": DOWN_BUDGET, "CRASH": 0.30}
UP_ATTACK_CAP = {"DEFENSIVE": 0.50, "STANDARD": 0.95, "HIGH_RISK": 0.50}

CATEGORY_CAP = {
    "UP": UP_ATTACK_CAP if ENABLE_UP_ATTACK else {"DEFENSIVE": 0.50, "STANDARD": 0.95, "HIGH_RISK": 0.50},
    "FLAT": {"DEFENSIVE": 0.60, "STANDARD": 0.85, "HIGH_RISK": 0.30},
    "DOWN": {"DEFENSIVE": DOWN_BUDGET, "STANDARD": DOWN_BUDGET, "HIGH_RISK": 0.20 if ENABLE_DOWN_65 else 0.15},
    "CRASH": {"DEFENSIVE": 0.30, "STANDARD": 0.30, "HIGH_RISK": 0.05},
}

MAX_NAMES = 10
ENTRY_RANK = 10
KEEP_RANK = 25
STOCK_CAP = 0.10
INDUSTRY_CAP = 0.30
DRIFT_BAND = 0.040

TREND_DAYS = 20
LONG_MA = 60
SLOPE_DAYS = 5
TREND_MOVE = 0.03
SHOCK_DAYS = 5
SHOCK_LOSS = 0.08
EXTREME_SHOCK_LOSS = 0.10

STOCK_DD_CUT = 0.15
STOCK_OVERHEAT_5D = 0.15


# ======================================================================
# 二、市场状态、连续仓位预算与回撤保护（无全局状态）
# ======================================================================

def build_exec_params(
    regime: str | None,
    *,
    enable_attack_constraints: bool = ENABLE_ATTACK_CONSTRAINTS,
    raise_standard_cap_to_budget: bool = RAISE_STANDARD_CAP_TO_BUDGET,
) -> dict[str, object]:
    """按市场状态生成执行约束字典（显式传参，替代全局变量 g.cur）。"""
    key = regime or "FLAT"
    params: dict[str, object] = {
        "max_names": MAX_NAMES,
        "stock_cap": STOCK_CAP,
        "industry_cap": INDUSTRY_CAP,
        "category_cap": dict(CATEGORY_CAP.get(key, CATEGORY_CAP["FLAT"])),
        "overheat": STOCK_OVERHEAT_5D,
        "keep_rank": KEEP_RANK,
        "drift_band": DRIFT_BAND,
    }
    if enable_attack_constraints and key == "UP":
        params["max_names"] = ATTACK_MAX_NAMES
        params["stock_cap"] = ATTACK_STOCK_CAP
        params["industry_cap"] = ATTACK_INDUSTRY_CAP
        params["category_cap"] = dict(ATTACK_CATEGORY_CAP)
        params["overheat"] = ATTACK_OVERHEAT_5D
    if raise_standard_cap_to_budget and key in ("UP", "FLAT"):
        params["category_cap"]["STANDARD"] = 0.95
    return params


def market_regime(
    closes: pd.Series,
    anchor_end,
    *,
    enable_up_attack: bool = ENABLE_UP_ATTACK,
) -> str | None:
    """四态判定（UP/FLAT/DOWN/CRASH），基于截至 anchor_end 的已收盘指数序列。"""
    needed = max(LONG_MA, TREND_DAYS + SLOPE_DAYS, TREND_DAYS + 1, SHOCK_DAYS + 1)
    before = closes[closes.index <= anchor_end].tail(needed)
    if (
        len(before) != needed
        or before.index[-1] != anchor_end
        or not all(math.isfinite(x) and x > 0 for x in before)
    ):
        return None
    tail_from_window = closes[closes.index >= before.index[0]]
    if not all(math.isfinite(x) and x > 0 for x in tail_from_window):
        return None
    shocks_all = closes / closes.shift(SHOCK_DAYS) - 1.0
    shocks = shocks_all[shocks_all.index >= anchor_end].dropna()
    min_shock = float(shocks.min()) if not shocks.empty else 0.0
    latest_close = float(before.iloc[-1])
    latest_ma60 = float(before.tail(LONG_MA).mean())
    if min_shock <= -EXTREME_SHOCK_LOSS + 1e-12:
        return "CRASH"
    if min_shock <= -SHOCK_LOSS + 1e-12:
        return "CRASH" if latest_close < latest_ma60 else "FLAT"
    move = float(before.iloc[-1]) / float(before.iloc[-1 - TREND_DAYS]) - 1.0
    slow = latest_ma60
    fast = float(before.tail(TREND_DAYS).mean())
    previous = float(before.iloc[:-SLOPE_DAYS].tail(TREND_DAYS).mean())
    up_threshold = UP_TREND_MOVE if enable_up_attack else TREND_MOVE
    if move > up_threshold and latest_close > slow and fast > previous:
        return "UP"
    if move < -TREND_MOVE and latest_close < slow and fast < previous:
        return "DOWN"
    return "FLAT"


def apply_up_hold_memory(
    idx_closes: pd.Series,
    prev_regime: str | None,
    regime: str | None,
    *,
    enabled: bool = ENABLE_UP_ATTACK and UP_HOLD_MEMORY,
) -> str | None:
    """UP 态滞回记忆：昨日 UP、今日初判 FLAT，若收盘仍在 MA60 上方且 20 日跌幅 <2%，维持 UP。"""
    if not enabled or prev_regime != "UP" or regime != "FLAT":
        return regime
    if len(idx_closes) < LONG_MA + 1:
        return regime
    latest_close = float(idx_closes.iloc[-1])
    ma60 = float(idx_closes.tail(LONG_MA).mean())
    mom20 = latest_close / float(idx_closes.iloc[-21]) - 1.0
    if latest_close > ma60 and mom20 > -0.02:
        return "UP"
    return regime


def continuous_budget(
    idx_closes: pd.Series,
    prev_date,
    regime: str | None = None,
    *,
    pos_mode: str = POS_MODE,
) -> float | None:
    """连续仓位映射：默认 VOL_TARGET（目标年化波动率 18% + MA60 趋势刹车）。"""
    before = idx_closes[idx_closes.index <= prev_date]
    if len(before) < LONG_MA + 1:
        return None
    if pos_mode == "FIXED":
        return FIXED_POS
    close_now = float(before.iloc[-1])
    ma60 = float(before.tail(LONG_MA).mean())
    if not (math.isfinite(close_now) and math.isfinite(ma60) and ma60 > 0):
        return None
    if pos_mode == "VOL_TARGET":
        ret = before.astype(float).pct_change().dropna().tail(VOL_LOOKBACK)
        if len(ret) < 20:
            return None
        vol_ann = float(ret.std(ddof=1)) * math.sqrt(ANNUAL_SESSIONS)
        if not math.isfinite(vol_ann):
            return None
        vol_ann = max(vol_ann, VOL_MIN_VOL)
        pos = VOL_TARGET / vol_ann
        if len(before) >= LONG_MA + SLOPE_DAYS:
            ma60_5ago = float(before.tail(LONG_MA + SLOPE_DAYS).iloc[:-SLOPE_DAYS].mean())
            if close_now < ma60 * VOL_TREND_BRAKE_DEV and ma60 <= ma60_5ago * 0.999:
                pos = min(pos, VOL_TREND_BRAKE_CAP)
        return max(VOL_FLOOR, min(1.0, pos))
    dev = close_now / ma60 - 1.0
    if regime == "UP":
        pos = 0.92 + 6.0 * dev
        return max(CONT_POS_MIN, min(0.98, pos))
    if regime == "DOWN":
        pos = 0.70 + 4.0 * dev
        return max(CONT_POS_MIN, min(CONT_POS_MAX, pos))
    pos = CONT_POS_BASE + CONT_POS_SLOPE * dev
    return max(CONT_POS_MIN, min(CONT_POS_MAX, pos))


def apply_index_overheat_cap(
    idx_closes: pd.Series,
    raw_budget: float,
    *,
    enabled: bool = ENABLE_INDEX_OVERHEAT_CAP,
) -> tuple[float, float | None, str]:
    """指数 60 日过热限仓：涨幅 ≥35% 限 65%，≥20% 限 80%。"""
    if not enabled or len(idx_closes) < LONG_MA + 1:
        return raw_budget, None, "NONE"
    prev_60 = float(idx_closes.iloc[-(LONG_MA + 1)])
    if prev_60 <= 0:
        return raw_budget, None, "NONE"
    idx_ret_60 = float(idx_closes.iloc[-1]) / prev_60 - 1.0
    if idx_ret_60 >= INDEX_OVERHEAT_60D_HARD:
        return min(raw_budget, INDEX_OVERHEAT_CAP_HARD), idx_ret_60, "HARD_OVERHEAT_CAP"
    if idx_ret_60 >= INDEX_OVERHEAT_60D:
        return min(raw_budget, INDEX_OVERHEAT_CAP), idx_ret_60, "SOFT_OVERHEAT_CAP"
    return raw_budget, idx_ret_60, "NONE"


def compute_portfolio_dd_cap(
    nav_history: list[float] | tuple[float, ...] | None,
    current_nav: float | None = None,
    *,
    enabled: bool = ENABLE_PORTFOLIO_DD_GUARD,
    window: int = DD_PEAK_WINDOW,
) -> float:
    """组合级滚动高点回撤保险（无全局状态；夜间无净值历史时返回 1.0）。"""
    if not enabled:
        return 1.0
    vals = [float(v) for v in (nav_history or ()) if v is not None and math.isfinite(float(v)) and float(v) > 0]
    if current_nav is not None and math.isfinite(float(current_nav)) and float(current_nav) > 0:
        vals.append(float(current_nav))
    if not vals:
        return 1.0
    tail = vals[-window:]
    peak = max(tail)
    now = tail[-1]
    dd = 1.0 - now / peak if peak > 0 else 0.0
    if dd >= PORTFOLIO_DD_HARD:
        return PORTFOLIO_DD_HARD_CAP
    if dd >= PORTFOLIO_DD_SOFT:
        return PORTFOLIO_DD_SOFT_CAP
    return 1.0


def resolve_market_state(
    idx_closes: pd.Series,
    anchor_end,
    *,
    nav_history: list[float] | tuple[float, ...] | None = None,
    current_nav: float | None = None,
    lookback_replay_days: int = 20,
    enable_continuous_budget: bool = ENABLE_CONTINUOUS_BUDGET,
) -> dict[str, object]:
    """无状态确定性回推当日与前一日市场状态、连续预算及收紧标志（供 prepare_daily 直接调用）。"""
    if idx_closes is None or idx_closes.empty:
        return {
            "status": "MARKET_DATA_PENDING",
            "regime": None,
            "prev_regime": None,
            "regime_changed": False,
            "raw_budget": 0.0,
            "overheat_cap_tag": "NONE",
            "index_ret_60d": None,
            "dd_cap": 1.0,
            "effective_budget": 0.0,
            "prev_effective_budget": None,
            "tightened": False,
            "exec_params": build_exec_params("FLAT"),
        }
    series = idx_closes.sort_index()
    series = series[series.index <= anchor_end]
    if series.empty or series.index[-1] != anchor_end:
        return {
            "status": "MARKET_DATA_PENDING",
            "regime": None,
            "prev_regime": None,
            "regime_changed": False,
            "raw_budget": 0.0,
            "overheat_cap_tag": "NONE",
            "index_ret_60d": None,
            "dd_cap": 1.0,
            "effective_budget": 0.0,
            "prev_effective_budget": None,
            "tightened": False,
            "exec_params": build_exec_params("FLAT"),
        }

    replay_dates = list(series.index[-max(2, lookback_replay_days):])
    prev_regime = None
    regime = None
    prev_budget = None
    cur_budget = None
    raw_budget = 0.0
    idx_ret_60 = None
    overheat_tag = "NONE"

    for d in replay_dates:
        sub = series[series.index <= d]
        r0 = market_regime(sub, d)
        if r0 is None:
            continue
        r_eff = apply_up_hold_memory(sub, regime, r0)
        if enable_continuous_budget:
            rb = continuous_budget(sub, d, r_eff)
            if rb is None:
                rb = MARKET_BUDGET.get(r_eff, 0.0)
            if r_eff == "CRASH":
                rb = min(rb, MARKET_BUDGET["CRASH"])
        else:
            rb = MARKET_BUDGET.get(r_eff, 0.0)
        capped_b, ret60, tag = apply_index_overheat_cap(sub, rb)
        prev_regime = regime
        regime = r_eff
        prev_budget = cur_budget
        cur_budget = capped_b
        raw_budget = rb
        idx_ret_60 = ret60
        overheat_tag = tag

    if regime is None or cur_budget is None:
        return {
            "status": "MARKET_DATA_PENDING",
            "regime": None,
            "prev_regime": None,
            "regime_changed": False,
            "raw_budget": 0.0,
            "overheat_cap_tag": "NONE",
            "index_ret_60d": None,
            "dd_cap": 1.0,
            "effective_budget": 0.0,
            "prev_effective_budget": None,
            "tightened": False,
            "exec_params": build_exec_params("FLAT"),
        }

    dd_cap = compute_portfolio_dd_cap(nav_history, current_nav)
    effective_budget = min(cur_budget, dd_cap)
    tightened = (
        prev_budget is not None
        and effective_budget < prev_budget - BUDGET_TIGHTEN_GAP
    )
    return {
        "status": "READY",
        "regime": regime,
        "prev_regime": prev_regime,
        "regime_changed": prev_regime is not None and regime != prev_regime,
        "raw_budget": raw_budget,
        "overheat_cap_tag": overheat_tag,
        "index_ret_60d": idx_ret_60,
        "dd_cap": dd_cap,
        "effective_budget": effective_budget,
        "prev_effective_budget": prev_budget,
        "tightened": tightened,
        "exec_params": build_exec_params(regime),
    }


# ======================================================================
# 三、个股技术风控（20日高点回撤止损 & 5日过热禁加）
# ======================================================================

def compute_stock_risk_controls(
    close_mat: pd.DataFrame,
    high_mat: pd.DataFrame | None,
    symbols: list[str] | tuple[str, ...] | set[str],
    *,
    stock_dd_cut: float = STOCK_DD_CUT,
    overheat_5d: float = STOCK_OVERHEAT_5D,
) -> tuple[dict[str, float], set[str], dict[str, list[str]]]:
    """基于已收盘复权行情面板计算个股技术风控（无聚宽依赖）。

    规则（A12）：
      - 20 日高点回撤 >= stock_dd_cut(15%) 且收盘 < MA20 -> risk_caps[s] = 0.0（止损退出）
      - 5 日涨幅 >= overheat_5d(15%) -> no_increase（防追高禁加仓）
    """
    risk_caps: dict[str, float] = {}
    no_increase: set[str] = set()
    reasons: dict[str, list[str]] = {}
    if close_mat is None or close_mat.empty or not symbols:
        return risk_caps, no_increase, reasons

    for s in symbols:
        if s not in close_mat.columns:
            continue
        c = close_mat[s].dropna()
        h = high_mat[s].dropna() if (high_mat is not None and s in high_mat.columns) else c
        if len(c) < 20:
            continue
        c_now = float(c.iloc[-1])
        ma20 = float(c.iloc[-20:].mean())
        peak20 = float(h.iloc[-20:].max()) if len(h) >= 20 else float(c.iloc[-20:].max())
        if peak20 > 0 and (c_now / peak20 - 1.0) <= -stock_dd_cut and c_now < ma20:
            risk_caps[s] = 0.0
            reasons.setdefault(s, []).append("TECH_DD_20D_BELOW_MA20")
        if len(c) >= 6 and float(c.iloc[-6]) > 0 and (c_now / float(c.iloc[-6]) - 1.0) >= overheat_5d:
            no_increase.add(s)
            reasons.setdefault(s, []).append("TECH_OVERHEAT_5D")
    return risk_caps, no_increase, reasons


# ======================================================================
# 四、统一目标组合构建与额度裁剪（修正行业缺失锁死与 BUDGET_TOPUP 越界）
# ======================================================================

def allocation_room(
    stock: str,
    weights: dict[str, float],
    styles: dict[str, str | None],
    industries: dict[str, str | None] | None,
    regime: str,
    budget: float | None = None,
    params: dict[str, object] | None = None,
    *,
    require_category: bool = True,
    require_industry: bool = True,
) -> tuple[float, str]:
    """返回可新增权重与最紧约束。

    关键适配：当课程平台无个股申万行业映射时，传 require_industry=False 可跳过行业上限，
    避免 METADATA_MISSING 锁死全部买入。
    """
    industries = industries or {}
    cfg = params or build_exec_params(regime)
    total_budget = MARKET_BUDGET[regime] if budget is None else float(budget)
    category = styles.get(stock)
    industry = industries.get(stock)
    if require_category and not category:
        return 0.0, "METADATA_MISSING"
    if require_industry and not industry:
        return 0.0, "METADATA_MISSING"

    constraints: list[tuple[float, str]] = [
        (total_budget - sum(weights.values()), "TOTAL_CAP"),
        (float(cfg["stock_cap"]) - weights.get(stock, 0.0), "STOCK_CAP"),
    ]
    if require_category:
        cat_cap_map = cfg["category_cap"]
        cat_used = sum(w for s, w in weights.items() if styles.get(s) in (category, None))
        constraints.append((float(cat_cap_map.get(category, 0.0)) - cat_used, "CATEGORY_CAP"))
    if require_industry:
        ind_used = sum(w for s, w in weights.items() if industries.get(s) in (industry, None))
        constraints.append((float(cfg["industry_cap"]) - ind_used, "INDUSTRY_CAP"))

    room, reason = min(constraints, key=lambda item: item[0])
    return max(0.0, room), reason


def build_targets(
    regime: str | None,
    scores: dict[str, float],
    universe,
    research,
    styles: dict[str, str | None],
    industries: dict[str, str | None] | None,
    current: dict[str, float],
    locked: dict[str, float],
    can_buy,
    risk_caps: dict[str, float] | None = None,
    no_increase=(),
    tightened: bool = False,
    budget: float | None = None,
    params: dict[str, object] | None = None,
    *,
    require_category: bool = True,
    require_industry: bool | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """生成完整目标权重字典与逐股原因。

    修正记录：
    1. 显式接收 params，彻底移除全局变量 g.cur；
    2. 当 industries 为空且未强制要求时，自动关闭行业上限校验（适配课程平台无个股行业表）；
    3. 修复 A12 BUDGET_TOPUP 阶段漏检 no_increase 与 risk_caps[s] 单股风险上限的漏洞。
    """
    industries = industries or {}
    if require_industry is None:
        require_industry = any(bool(v) for v in industries.values())
    risk_caps = risk_caps or {}
    no_increase_set = set(no_increase)
    can_buy_set = set(can_buy)
    universe_set = set(universe)
    cfg = params or build_exec_params(regime)
    stock_cap = float(cfg["stock_cap"])
    max_names = int(cfg["max_names"])
    keep_rank = int(cfg.get("keep_rank", KEEP_RANK))
    drift_band = float(cfg.get("drift_band", DRIFT_BAND))

    ranked = sorted(
        (s for s in research if s in universe_set and s in scores and math.isfinite(scores[s])),
        key=lambda s: (-scores[s], s),
    )
    if regime is None:
        # 缺指数时保留旧仓，仍执行已确认的资格退出和单股风控。
        targets = {
            s: max(locked.get(s, 0.0), min(w, stock_cap, risk_caps.get(s, stock_cap)) if s in universe_set else 0.0)
            for s, w in current.items()
        }
        return targets, {s: "MARKET_DATA_PENDING" for s in targets}

    eff_budget = MARKET_BUDGET[regime] if budget is None else float(budget)
    eff_budget = max(0.0, min(1.0, eff_budget))

    targets: dict[str, float] = {s: float(locked.get(s, 0.0)) for s in current}
    reasons: dict[str, str] = {s: "EXIT_RANK_OR_UNIVERSE" for s in current}

    for s, w in current.items():
        missing_meta = (require_category and not styles.get(s)) or (require_industry and not industries.get(s))
        if s in universe_set and (missing_meta or (s in research and s not in ranked)):
            targets[s] = max(targets[s], min(w, risk_caps.get(s, stock_cap), stock_cap))
            reasons[s] = "DATA_PENDING_HOLD"
        elif targets[s] > 0:
            reasons[s] = "LOCKED_POSITION"

    retained = [
        s for s in ranked[:keep_rank]
        if current.get(s, 0.0) > 0 and risk_caps.get(s, stock_cap) > 1e-6
    ]
    order = list(dict.fromkeys(retained + ranked))
    unit = min(stock_cap, eff_budget / max_names) if max_names > 0 else stock_cap

    for s in order:
        if sum(targets.values()) >= eff_budget - 1e-4:
            break
        if (require_category and not styles.get(s)) or (require_industry and not industries.get(s)):
            reasons[s] = "DATA_PENDING"
            continue
        base = targets.get(s, 0.0)
        if not base and sum(1 for w in targets.values() if w > 1e-10) >= max_names:
            reasons[s] = "NO_FREE_SLOT"
            continue
        ceiling = min(unit, stock_cap, risk_caps.get(s, stock_cap))
        if ceiling <= 1e-6:
            reasons[s] = "STOCK_RISK_CAP"
            continue
        if s in no_increase_set or s not in can_buy_set:
            ceiling = min(ceiling, current.get(s, 0.0))
        room, limit = allocation_room(
            s, targets, styles, industries, regime, eff_budget, cfg,
            require_category=require_category, require_industry=require_industry,
        )
        extra = max(0.0, min(ceiling - base, room))
        targets[s] = base + (extra if extra > 1e-12 else 0.0)
        if room + 1e-12 < ceiling - base:
            reasons[s] = limit
        elif ceiling < unit:
            reasons[s] = "BUY_DIRECTION_OR_NO_INCREASE" if s not in can_buy_set or s in no_increase_set else "STOCK_RISK_CAP"
        else:
            reasons[s] = "LOCKED_POSITION" if base > ceiling else "RANK_AND_BUDGET"

    # 忽略小幅普通调仓，但不阻止新建、退出、欠配补仓或风险/预算收紧。
    current_total = sum(current.values())
    under_invested = current_total < eff_budget - 0.05
    if not under_invested:
        for s, w in current.items():
            t = targets.get(s, 0.0)
            if t <= 0 or abs(t - w) >= drift_band or w > risk_caps.get(s, stock_cap) or (tightened and t < w):
                continue
            if w <= t or (
                w - t <= allocation_room(
                    s, targets, styles, industries, regime, eff_budget, cfg,
                    require_category=require_category, require_industry=require_industry,
                )[0] + 1e-12
            ):
                targets[s] = w
                reasons[s] = "DRIFT_BAND"

    # 预算补足（BUDGET_TOPUP）：修复 A12 漏检 no_increase 与 risk_caps[s] 单股风险上限的问题。
    if can_buy_set and sum(targets.values()) < eff_budget - 0.02:
        for s in order:
            if sum(targets.values()) >= eff_budget - 1e-4:
                break
            if s not in can_buy_set or s in no_increase_set:
                continue
            per_stock_limit = min(stock_cap, risk_caps.get(s, stock_cap))
            if per_stock_limit <= 1e-6:
                continue
            if (require_category and not styles.get(s)) or (require_industry and not industries.get(s)):
                continue
            if s not in targets and sum(1 for w in targets.values() if w > 1e-10) >= max_names:
                continue
            room, _ = allocation_room(
                s, targets, styles, industries, regime, eff_budget, cfg,
                require_category=require_category, require_industry=require_industry,
            )
            add = min(room, per_stock_limit - targets.get(s, 0.0))
            if add > 1e-6:
                targets[s] = targets.get(s, 0.0) + add
                reasons[s] = "BUDGET_TOPUP"

    # 最终总额防越界回缩（严格保留 locked 底仓不突破 T+1）
    total_target = sum(targets.values())
    if total_target > eff_budget + 1e-9:
        excess = total_target - eff_budget
        adjustable = [s for s in targets if targets[s] > locked.get(s, 0.0) + 1e-9]
        adj_sum = sum(targets[s] - locked.get(s, 0.0) for s in adjustable)
        if adj_sum > 0:
            for s in adjustable:
                targets[s] -= excess * (targets[s] - locked.get(s, 0.0)) / adj_sum

    return targets, reasons
