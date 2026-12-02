# -*- coding: utf-8 -*-
"""中证500 组合状态、连续预算与统一风控决策（按 A12 V11 拆分并修正平台适配问题）。

权重均以账户总资产为分母，返回完整目标组合与逐股原因。
所有函数均为无状态纯函数（不依赖聚宽全局变量 g），可直接被课程 Agent 的
prepare_daily / initialize_execution / on_market_update 复用。
"""
from __future__ import annotations

import json
import math
import pandas as pd

# ======================================================================
# 一、A12 组合与风控参数（研究试验值，单一来源）
# ======================================================================

PORTFOLIO_VERSION = "v11-planb-daily-capped"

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
DEFAULT_INITIAL_NAV = 1.0
PORTFOLIO_DD_SOFT = 0.10
PORTFOLIO_DD_SOFT_CAP = 0.75
PORTFOLIO_DD_HARD = 0.15
PORTFOLIO_DD_HARD_CAP = 0.60

ENABLE_LIQUIDITY_GUARD = True
ADV_LOOKBACK_DAYS = 20
MAX_ORDER_ADV_PARTICIPATION = 0.01  # 单日单股计划买入额不超过 20 日日均成交额（元）的 1%
MIN_ADV_YUAN = 10_000_000.0         # 20 日日均成交额低于 1000 万元时禁止新增买入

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
STOCK_STOP_COOLDOWN_DAYS = 7  # 止损后冷却 7 个交易日，防止反转因子 rev_20 立即买回（Whipsaw）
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
    initial_nav: float = DEFAULT_INITIAL_NAV,
) -> float:
    """组合级滚动高点回撤保险（无全局状态；即使未传 nav_history，也按 initial_nav=1.0 自动兜底）。"""
    if not enabled:
        return 1.0
    vals = [float(v) for v in (nav_history or ()) if v is not None and math.isfinite(float(v)) and float(v) > 0]
    if current_nav is not None and math.isfinite(float(current_nav)) and float(current_nav) > 0:
        vals.append(float(current_nav))
    if not vals:
        return 1.0
    tail = vals[-window:]
    peak = max(tail)
    if initial_nav is not None and math.isfinite(float(initial_nav)) and float(initial_nav) > 0:
        peak = max(peak, float(initial_nav))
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
    cooldown_days: int = STOCK_STOP_COOLDOWN_DAYS,
) -> tuple[dict[str, float], set[str], dict[str, list[str]]]:
    """基于已收盘复权行情面板计算个股技术风控（无状态，含止损后冷却期）。

    规则：
      - 当日 20 日高点回撤 >= stock_dd_cut(15%) 且收盘 < MA20 -> risk_caps[s] = 0.0 + no_increase（止损退出）
      - 过去 1..cooldown_days(7) 个交易日内曾触发上述止损条件 -> no_increase（止损冷却期，防止 rev_20 立即买回）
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
        if len(c) < 20:
            continue
        if high_mat is not None and s in high_mat.columns:
            h_aligned = high_mat[s].reindex(c.index).fillna(c)
        else:
            h_aligned = c

        c_now = float(c.iloc[-1])
        ma20 = float(c.iloc[-20:].mean())
        peak20 = float(h_aligned.iloc[-20:].max())
        stopped_today = peak20 > 0 and (c_now / peak20 - 1.0) <= -stock_dd_cut and c_now < ma20
        if stopped_today:
            risk_caps[s] = 0.0
            reasons.setdefault(s, []).append("TECH_DD_20D_BELOW_MA20")
        elif cooldown_days > 0:
            max_offset = min(int(cooldown_days), len(c) - 20)
            for offset in range(1, max_offset + 1):
                end = len(c) - offset
                c_hist = float(c.iloc[end - 1])
                ma20_hist = float(c.iloc[end - 20 : end].mean())
                peak20_hist = float(h_aligned.iloc[end - 20 : end].max())
                if peak20_hist > 0 and (c_hist / peak20_hist - 1.0) <= -stock_dd_cut and c_hist < ma20_hist:
                    no_increase.add(s)
                    reasons.setdefault(s, []).append("TECH_DD_STOP_COOLDOWN")
                    break

        if len(c) >= 6 and float(c.iloc[-6]) > 0 and (c_now / float(c.iloc[-6]) - 1.0) >= overheat_5d:
            no_increase.add(s)
            reasons.setdefault(s, []).append("TECH_OVERHEAT_5D")
    return risk_caps, no_increase, reasons


def compute_adv_20d(
    amt_mat: pd.DataFrame | None,
    symbols: list[str] | tuple[str, ...] | set[str],
    *,
    lookback: int = ADV_LOOKBACK_DAYS,
    min_valid_days: int = 5,
) -> dict[str, float]:
    """计算标的近 20 日日均成交额（单位：元，已由真实样例核定 daily_bars.amount 为元）。"""
    adv: dict[str, float] = {}
    if amt_mat is None or amt_mat.empty or not symbols:
        return adv
    for s in symbols:
        if s not in amt_mat.columns:
            continue
        series = pd.to_numeric(amt_mat[s], errors="coerce").dropna().tail(lookback)
        valid = series[series > 0]
        if len(valid) >= min_valid_days:
            mean_val = float(valid.mean())
            if math.isfinite(mean_val) and mean_val > 0.0:
                adv[s] = mean_val
    return adv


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
    allow_topup: bool = True,
    force_keep=(),
) -> tuple[dict[str, float], dict[str, str]]:
    """生成完整目标权重字典与逐股原因。

    修正记录：
    1. 显式接收 params，彻底移除全局变量 g.cur；
    2. 当 industries 为空且未强制要求时，自动关闭行业上限校验（适配课程平台无个股行业表）；
    3. 修复 A12 BUDGET_TOPUP 阶段漏检 no_increase 与 risk_caps[s] 单股风险上限的漏洞；
    4. 支持 force_keep（供方案 B 日频限额平滑调仓保护当日未获替换的老仓，只保留不加仓）。
    """
    industries = industries or {}
    if require_industry is None:
        require_industry = any(bool(v) for v in industries.values())
    risk_caps = risk_caps or {}
    no_increase_set = set(no_increase)
    can_buy_set = set(can_buy)
    universe_set = set(universe)
    force_keep_set = set(force_keep)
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
    extra_keep = [
        s for s in sorted(force_keep_set)
        if s in universe_set
        and current.get(s, 0.0) > 0
        and risk_caps.get(s, stock_cap) > 1e-6
        and s not in retained
    ]
    extra_keep_set = set(extra_keep)
    order = list(dict.fromkeys(retained + extra_keep + ranked))
    unit = min(stock_cap, eff_budget / max_names) if max_names > 0 else stock_cap

    for s in order:
        if sum(targets.values()) >= eff_budget - 1e-4:
            break
        if (require_category and not styles.get(s)) or (require_industry and not industries.get(s)):
            if reasons.get(s) != "DATA_PENDING_HOLD":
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
        if s in no_increase_set or s not in can_buy_set or s in extra_keep_set:
            ceiling = min(ceiling, current.get(s, 0.0))
        room, limit = allocation_room(
            s, targets, styles, industries, regime, eff_budget, cfg,
            require_category=require_category, require_industry=require_industry,
        )
        extra = max(0.0, min(ceiling - base, room))
        targets[s] = base + (extra if extra > 1e-12 else 0.0)
        if room + 1e-12 < ceiling - base:
            reasons[s] = limit
        elif s in extra_keep_set:
            reasons[s] = "DAILY_CAP_KEEP"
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

    # 预算补足（BUDGET_TOPUP）：修复 A12 漏检 no_increase 与 risk_caps[s] 单股风险上限的问题；
    # 若存在锁仓待退风险股，allow_topup=False 自动暂停激进补满；force_keep 老仓不参与顶仓。
    if allow_topup and can_buy_set and sum(targets.values()) < eff_budget - 0.02:
        for s in order:
            if sum(targets.values()) >= eff_budget - 1e-4:
                break
            if s not in can_buy_set or s in no_increase_set or s in extra_keep_set:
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


# ======================================================================
# 五、方案 B（日频限额平滑调仓）与开盘前初始化（initialize_execution）纯函数
# ======================================================================

UNDER_INVESTED_GAP = 0.05
DAILY_MAX_NEW_ENTRIES = 2                   # 正常持仓日每日最多新进 2 只新股
DAILY_MIN_SCORE_MARGIN = 0.05               # 普通换股：新股综合分须高出被换老股 >= 0.05（负面新闻老仓免除此门槛）
INITIAL_BUILD_CURRENT_MAX = 0.10            # 开盘总仓位 < 10% 视为空仓/首日启动建仓
INITIAL_BUILD_HIGH_BUDGET_THRESHOLD = 0.50  # 有效预算 > 50% 视为高预算
INITIAL_BUILD_FIRST_DAY_FRACTION = 0.60     # 高预算首日先建 60% × effective_budget，次日自动补齐至 100%
REBALANCE_MODE_PRIORITY: dict[str, int] = {
    "HOLD_ONLY": 0,
    "RISK_ONLY": 1,
    "DAILY_CAPPED": 2,
    "DAILY_BUILD": 3,
}
ALLOWED_INIT_PARAM_KEYS = frozenset({
    "trading_enabled",
    "rebalance_mode_override",
    "max_budget",
    "budget_scale",
    "blocked_symbols",
    "exit_symbols",
    "symbol_caps",
    "turn_fraction",
    "nav_history",
    "daily_max_new_entries",
    "daily_min_score_margin",
})


def _is_canonical_symbol(value: object) -> bool:
    return isinstance(value, str) and len(value) == 6 and value.isdigit()


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def parse_initialization_parameters(raw_text: str | None) -> dict[str, object]:
    """解析并白名单校验开盘前冻结的 parameters.json（不受信任数据，只紧不松）。

    绝不因 JSON 损坏、类型错误或非法字段抛出异常；全部违规项记录至 ignored_overrides。
    """
    result: dict[str, object] = {
        "present": False,
        "valid_json": True,
        "trading_enabled": None,
        "rebalance_mode_override": None,
        "max_budget": None,
        "budget_scale": None,
        "blocked_symbols": [],
        "exit_symbols": [],
        "symbol_caps": {},
        "turn_fraction": None,
        "nav_history": [],
        "daily_max_new_entries": None,
        "daily_min_score_margin": None,
        "applied_overrides": [],
        "ignored_overrides": [],
    }
    if raw_text is None or not raw_text.strip():
        return result

    result["present"] = True
    try:
        parsed = json.loads(raw_text)
    except Exception:
        result["valid_json"] = False
        result["ignored_overrides"] = ["INVALID_JSON"]
        return result

    if not isinstance(parsed, dict):
        result["valid_json"] = False
        result["ignored_overrides"] = ["ROOT_NOT_OBJECT"]
        return result

    applied: list[str] = []
    ignored: list[str] = []

    for key in sorted(parsed):
        if key not in ALLOWED_INIT_PARAM_KEYS:
            ignored.append(f"UNKNOWN_KEY:{str(key)[:40]}")

    # 1) trading_enabled: 仅 False 生效（暂停当日交易）；True 为无害声明，不能绕过安全门禁
    if "trading_enabled" in parsed:
        val = parsed["trading_enabled"]
        if isinstance(val, bool):
            result["trading_enabled"] = val
            if val is False:
                applied.append("trading_enabled=false")
            else:
                applied.append("trading_enabled=true(noop)")
        else:
            ignored.append("INVALID_TYPE:trading_enabled")

    # 2) rebalance_mode_override: HOLD_ONLY | RISK_ONLY | DAILY_CAPPED | DAILY_BUILD（严格只紧不松）
    if "rebalance_mode_override" in parsed:
        val = parsed["rebalance_mode_override"]
        if isinstance(val, str) and val.upper() in REBALANCE_MODE_PRIORITY:
            mode_val = val.upper()
            result["rebalance_mode_override"] = mode_val
            applied.append(f"rebalance_mode_override={mode_val}")
        else:
            ignored.append("INVALID_VALUE:rebalance_mode_override")

    # 3) max_budget: [0.0, 1.0]，仅收紧总仓位上限
    if "max_budget" in parsed:
        f = _as_finite_float(parsed["max_budget"])
        if f is not None and 0.0 <= f <= 1.0:
            result["max_budget"] = f
            applied.append(f"max_budget={f:.4f}")
        else:
            ignored.append("INVALID_VALUE:max_budget")

    # 4) budget_scale: [0.0, 1.0]，仅按比例下调总预算（禁止 > 1.0 加杠杆/放宽）
    if "budget_scale" in parsed:
        f = _as_finite_float(parsed["budget_scale"])
        if f is not None and 0.0 <= f <= 1.0:
            result["budget_scale"] = f
            applied.append(f"budget_scale={f:.4f}")
        else:
            ignored.append("INVALID_VALUE:budget_scale")

    # 5) blocked_symbols: 临时禁买/禁加列表
    if "blocked_symbols" in parsed:
        raw_list = parsed["blocked_symbols"]
        if isinstance(raw_list, list):
            valid_syms: list[str] = []
            for item in raw_list:
                if _is_canonical_symbol(item):
                    valid_syms.append(item)
                else:
                    ignored.append(f"INVALID_SYMBOL:blocked_symbols:{str(item)[:20]}")
            valid_syms = sorted(set(valid_syms))
            result["blocked_symbols"] = valid_syms
            if valid_syms:
                applied.append(f"blocked_symbols={len(valid_syms)}")
        else:
            ignored.append("INVALID_TYPE:blocked_symbols")

    # 6) exit_symbols: 临时强制清仓列表（受 T+1 约束）
    if "exit_symbols" in parsed:
        raw_list = parsed["exit_symbols"]
        if isinstance(raw_list, list):
            valid_syms = []
            for item in raw_list:
                if _is_canonical_symbol(item):
                    valid_syms.append(item)
                else:
                    ignored.append(f"INVALID_SYMBOL:exit_symbols:{str(item)[:20]}")
            valid_syms = sorted(set(valid_syms))
            result["exit_symbols"] = valid_syms
            if valid_syms:
                applied.append(f"exit_symbols={len(valid_syms)}")
        else:
            ignored.append("INVALID_TYPE:exit_symbols")

    # 7) symbol_caps: 临时单股上限（取 min，只紧不松）
    if "symbol_caps" in parsed:
        raw_map = parsed["symbol_caps"]
        if isinstance(raw_map, dict):
            valid_caps: dict[str, float] = {}
            for sym, cap_val in sorted(raw_map.items()):
                f = _as_finite_float(cap_val)
                if _is_canonical_symbol(sym) and f is not None and 0.0 <= f <= 1.0:
                    valid_caps[sym] = f
                else:
                    ignored.append(f"INVALID_ENTRY:symbol_caps:{str(sym)[:20]}")
            result["symbol_caps"] = valid_caps
            if valid_caps:
                applied.append(f"symbol_caps={len(valid_caps)}")
        else:
            ignored.append("INVALID_TYPE:symbol_caps")

    # 8) turn_fraction: (0.0, 1.0]，渐进换仓比例（不延迟强制风控减仓/退出）
    if "turn_fraction" in parsed:
        f = _as_finite_float(parsed["turn_fraction"])
        if f is not None and 0.0 < f <= 1.0:
            result["turn_fraction"] = f
            applied.append(f"turn_fraction={f:.4f}")
        else:
            ignored.append("INVALID_VALUE:turn_fraction")

    # 9) nav_history: 近期净值序列（正有限浮点，保留最近 DD_PEAK_WINDOW 期）
    if "nav_history" in parsed:
        raw_navs = parsed["nav_history"]
        if isinstance(raw_navs, list):
            valid_navs: list[float] = []
            bad_count = 0
            for item in raw_navs:
                f = _as_finite_float(item)
                if f is not None and f > 0.0:
                    valid_navs.append(f)
                else:
                    bad_count += 1
            if bad_count:
                ignored.append(f"INVALID_ENTRIES:nav_history:{bad_count}")
            if valid_navs:
                result["nav_history"] = valid_navs[-DD_PEAK_WINDOW:]
                applied.append(f"nav_history={len(result['nav_history'])}")
        else:
            ignored.append("INVALID_TYPE:nav_history")

    # 10) daily_max_new_entries: [0, DAILY_MAX_NEW_ENTRIES]，仅允许收紧每日新进上限
    if "daily_max_new_entries" in parsed:
        val = parsed["daily_max_new_entries"]
        if isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= DAILY_MAX_NEW_ENTRIES:
            result["daily_max_new_entries"] = val
            applied.append(f"daily_max_new_entries={val}")
        else:
            ignored.append("INVALID_VALUE:daily_max_new_entries")

    # 11) daily_min_score_margin: [DAILY_MIN_SCORE_MARGIN, 1.0]，仅允许提高换股分差门槛
    if "daily_min_score_margin" in parsed:
        f = _as_finite_float(parsed["daily_min_score_margin"])
        if f is not None and DAILY_MIN_SCORE_MARGIN <= f <= 1.0:
            result["daily_min_score_margin"] = f
            applied.append(f"daily_min_score_margin={f:.4f}")
        else:
            ignored.append("INVALID_VALUE:daily_min_score_margin")

    result["applied_overrides"] = applied[:100]
    result["ignored_overrides"] = ignored[:100]
    return result


def inspect_opening_account(
    account,
    eligible: set[str] | list[str] | tuple[str, ...],
    styles: dict[str, str | None],
    risk_caps: dict[str, float],
    exit_symbols: set[str] | list[str] | tuple[str, ...],
    *,
    stock_cap: float = STOCK_CAP,
) -> dict[str, object]:
    """盘点开盘前真实账户：计算持仓权重、T+1 锁仓底仓及老仓风控/资格诊断。"""
    eligible_set = set(eligible)
    exit_set = set(exit_symbols)

    equity = _as_finite_float(getattr(account, "equity", None))
    nav = _as_finite_float(getattr(account, "nav", None))
    cash = _as_finite_float(getattr(account, "cash", None))

    equity_val = equity if (equity is not None and equity > 0.0) else 0.0
    nav_val = nav if (nav is not None and nav > 0.0) else 0.0
    cash_val = cash if (cash is not None and cash >= 0.0) else 0.0
    equity_ok = equity is not None and equity > 0.0
    cash_weight = max(0.0, min(1.0, cash_val / equity_val)) if equity_ok else 1.0

    current_weights: dict[str, float] = {}
    locked_weights: dict[str, float] = {}
    stale_symbols: list[str] = []
    out_of_universe: list[str] = []
    missing_style_positions: list[str] = []
    pending_exit_symbols: list[str] = []
    risk_breach_positions: list[str] = []
    account_issues: list[str] = []

    if not equity_ok:
        account_issues.append("INVALID_OPENING_EQUITY")

    positions = getattr(account, "positions", None) or {}
    for sym in sorted(positions):
        pos = positions[sym]
        qty = _as_finite_float(getattr(pos, "quantity", 0.0)) or 0.0
        weight = _as_finite_float(getattr(pos, "weight", 0.0)) or 0.0
        if qty <= 0.0 and weight <= 0.0:
            continue
        w = max(0.0, weight)
        current_weights[sym] = w

        # 按 SDK 契约：sellable_quantity is None 时不能假设全量可卖，保守全部锁定
        sellable_raw = getattr(pos, "sellable_quantity", None)
        if sellable_raw is None:
            locked_w = w
            account_issues.append(f"SELLABLE_QTY_UNKNOWN:{sym}")
        else:
            sellable_val = _as_finite_float(sellable_raw)
            if sellable_val is None:
                locked_w = w
                account_issues.append(f"SELLABLE_QTY_INVALID:{sym}")
            elif qty > 0.0:
                sellable_clamped = max(0.0, min(qty, sellable_val))
                locked_w = w * (qty - sellable_clamped) / qty
            else:
                locked_w = w
        if locked_w > 1e-9:
            locked_weights[sym] = locked_w

        if getattr(pos, "mark_is_stale", None) is True:
            stale_symbols.append(sym)
            account_issues.append(f"STALE_MARK:{sym}")

        if sym not in eligible_set:
            out_of_universe.append(sym)
        if not styles.get(sym):
            missing_style_positions.append(sym)

        cap_for_sym = risk_caps.get(sym, stock_cap)
        if sym in exit_set or cap_for_sym <= 1e-6 or sym not in eligible_set:
            pending_exit_symbols.append(sym)
        elif w > min(stock_cap, cap_for_sym) + 1e-6:
            risk_breach_positions.append(sym)

    return {
        "equity_ok": equity_ok,
        "opening_equity": equity_val,
        "opening_nav": nav_val,
        "opening_cash": cash_val,
        "opening_cash_weight": cash_weight,
        "current_weights": current_weights,
        "locked_weights": locked_weights,
        "stale_symbols": sorted(set(stale_symbols)),
        "out_of_universe": sorted(set(out_of_universe)),
        "missing_style_positions": sorted(set(missing_style_positions)),
        "pending_exit_symbols": sorted(set(pending_exit_symbols)),
        "risk_breach_positions": sorted(set(risk_breach_positions)),
        "account_issues": account_issues,
    }


def determine_rebalance_mode(
    *,
    portfolio_ready: bool,
    equity_ok: bool,
    remaining_rebalances: int,
    stale_symbols: list[str] | tuple[str, ...],
    current_total_weight: float,
    effective_budget: float,
    has_positions: bool = True,
    manual_trading_enabled: bool | None = None,
    mode_override: str | None = None,
) -> tuple[str, list[str], list[str]]:
    """按方案 B（日频限额平滑调仓）判定当日调仓模式（DAILY_BUILD / DAILY_CAPPED / RISK_ONLY / HOLD_ONLY）。

    规则：
    - 任何硬门禁不满足（人工暂停、权益异常、无剩余额度、估价过时、研究未就绪）→ HOLD_ONLY；
    - 空仓启动或严重欠配（current_total < effective_budget - 5%）→ DAILY_BUILD（不受每日 2 只新进上限约束，确保及时建仓/次日补齐）；
    - 其余正常交易日 → DAILY_CAPPED（每日按最新 V11+新闻综合分执行限额平滑调仓，强制风控退出不设限，普通新进 <= 2 只且分差 >= 0.05）；
    - 人工 mode_override 严格遵守“只紧不松”原则（HOLD_ONLY < RISK_ONLY < DAILY_CAPPED < DAILY_BUILD）。
    """
    reasons: list[str] = []
    ignored: list[str] = []

    if manual_trading_enabled is False:
        reasons.append("MANUAL_PAUSE_TRADING")
    if not equity_ok:
        reasons.append("INVALID_OPENING_EQUITY")
    if remaining_rebalances <= 0:
        reasons.append("NO_REMAINING_REBALANCES")
    if stale_symbols:
        reasons.append("STALE_OPENING_MARKS")
    if not portfolio_ready:
        reasons.append("PLAN_NOT_PORTFOLIO_READY")

    if reasons:
        mode = "HOLD_ONLY"
    elif (not has_positions) or (current_total_weight < effective_budget - UNDER_INVESTED_GAP):
        mode = "DAILY_BUILD"
        reasons.append("INITIAL_OR_UNDERINVESTED_BUILD")
    else:
        mode = "DAILY_CAPPED"
        reasons.append("DAILY_CAPPED_SMOOTH_REBALANCE")

    if mode_override in REBALANCE_MODE_PRIORITY:
        if REBALANCE_MODE_PRIORITY[mode_override] < REBALANCE_MODE_PRIORITY[mode]:
            mode = mode_override
            reasons.append(f"MANUAL_MODE_TIGHTENED:{mode_override}")
        elif REBALANCE_MODE_PRIORITY[mode_override] > REBALANCE_MODE_PRIORITY[mode]:
            ignored.append(f"REBALANCE_MODE_RELAXATION_IGNORED:{mode_override}")

    return mode, reasons, ignored


def build_daily_capped_targets(
    *,
    regime: str | None,
    scores: dict[str, float],
    universe,
    research,
    styles: dict[str, str | None],
    current: dict[str, float],
    locked: dict[str, float],
    can_buy,
    risk_caps: dict[str, float] | None = None,
    no_increase=(),
    exit_set=(),
    news_scores: dict[str, float] | None = None,
    tightened: bool = False,
    budget: float | None = None,
    params: dict[str, object] | None = None,
    require_category: bool = True,
    allow_topup: bool = True,
    daily_max_new_entries: int = DAILY_MAX_NEW_ENTRIES,
    daily_min_score_margin: float = DAILY_MIN_SCORE_MARGIN,
) -> tuple[dict[str, float], dict[str, str], list[str]]:
    """方案 B 核心：先算当日理想目标，再对非风控替换施加【每日最多新进 2 只 + 最小综合分差 0.05】护栏。

    说明：
    - 强制风控退出（调出中证500、技术止损、新闻 EXIT_WHEN_SELLABLE、人工 exit_symbols）永不受限；
    - 原本不满 MAX_NAMES 或强制退出腾出的空位可优先买入新股（仍受每日新进上限约束）；
    - 普通满仓换股要求新股综合分高出被换老股 >= daily_min_score_margin（若老股带负面新闻 news_score < 0 则免除此分差门槛）。
    """
    ideal_targets, ideal_reasons = build_targets(
        regime=regime,
        scores=scores,
        universe=universe,
        research=research,
        styles=styles,
        industries=None,
        current=current,
        locked=locked,
        can_buy=can_buy,
        risk_caps=risk_caps,
        no_increase=no_increase,
        tightened=tightened,
        budget=budget,
        params=params,
        require_category=require_category,
        require_industry=False,
        allow_topup=allow_topup,
    )
    risk_caps_map = risk_caps or {}
    news_map = news_scores or {}
    universe_set = set(universe)
    exit_syms = set(exit_set)
    cfg = params or build_exec_params(regime)
    stock_cap = float(cfg["stock_cap"])
    max_names = int(cfg["max_names"])
    max_entries = max(0, int(daily_max_new_entries))
    min_margin = max(0.0, float(daily_min_score_margin))

    def _is_mandatory_exit(sym: str) -> bool:
        return (
            sym not in universe_set
            or sym in exit_syms
            or risk_caps_map.get(sym, stock_cap) <= 1e-6
        )

    mandatory_exits = [s for s in current if _is_mandatory_exit(s)]
    discretionary_exits = sorted(
        [
            s for s in current
            if not _is_mandatory_exit(s)
            and ideal_targets.get(s, 0.0) <= 1e-6
            and locked.get(s, 0.0) <= 1e-6
        ],
        key=lambda s: (scores.get(s, -1.0), s),
    )
    proposed_new = sorted(
        [s for s, w in ideal_targets.items() if w > 1e-6 and current.get(s, 0.0) <= 1e-6],
        key=lambda s: (-scores.get(s, -1.0), s),
    )

    if not discretionary_exits and len(proposed_new) <= max_entries:
        return ideal_targets, ideal_reasons, proposed_new

    free_slots = max(0, max_names - (len(current) - len(mandatory_exits)))
    approved_new: list[str] = []
    approved_disc_exits: list[str] = []
    disc_queue = list(discretionary_exits)

    for cand in proposed_new:
        if len(approved_new) >= max_entries:
            break
        if free_slots > 0:
            approved_new.append(cand)
            free_slots -= 1
        elif disc_queue:
            weakest = disc_queue[0]
            old_sc = scores.get(weakest, 0.0)
            new_sc = scores.get(cand, 0.0)
            if (new_sc - old_sc >= min_margin) or (news_map.get(weakest, 0.0) < 0.0):
                approved_new.append(cand)
                approved_disc_exits.append(disc_queue.pop(0))

    force_keep = [s for s in discretionary_exits if s not in approved_disc_exits]
    restricted_can_buy = (set(current.keys()) | set(approved_new)) & set(can_buy)
    targets, reasons = build_targets(
        regime=regime,
        scores=scores,
        universe=universe,
        research=research,
        styles=styles,
        industries=None,
        current=current,
        locked=locked,
        can_buy=restricted_can_buy,
        risk_caps=risk_caps,
        no_increase=no_increase,
        tightened=tightened,
        budget=budget,
        params=cfg,
        require_category=require_category,
        require_industry=False,
        allow_topup=allow_topup,
        force_keep=force_keep,
    )
    return targets, reasons, approved_new


def _build_risk_only_targets(
    current: dict[str, float],
    locked: dict[str, float],
    eligible_set: set[str],
    exit_set: set[str],
    risk_caps: dict[str, float],
    effective_budget: float,
    stock_cap: float,
) -> tuple[dict[str, float], dict[str, str]]:
    """人工收紧 RISK_ONLY 模式：仅执行退出、单股风控减仓与总预算收缩，绝不新买或加仓。"""
    targets: dict[str, float] = {}
    reasons: dict[str, str] = {}

    for s in sorted(current):
        w = current[s]
        floor_w = min(w, locked.get(s, 0.0))
        cap_s = min(stock_cap, risk_caps.get(s, stock_cap))
        if s not in eligible_set or s in exit_set or cap_s <= 1e-6:
            targets[s] = floor_w
            reasons[s] = "LOCKED_PENDING_EXIT" if floor_w > 1e-9 else "RISK_OR_UNIVERSE_EXIT"
        else:
            t = max(floor_w, min(w, cap_s))
            targets[s] = t
            if t < w - 1e-9:
                reasons[s] = "RISK_CAP_REDUCE"
            elif floor_w > cap_s + 1e-9:
                reasons[s] = "LOCKED_ABOVE_RISK_CAP"
            else:
                reasons[s] = "RISK_ONLY_HOLD"

    total = sum(targets.values())
    if total > effective_budget + 1e-9:
        excess = total - effective_budget
        adjustable = [s for s in sorted(targets) if targets[s] > locked.get(s, 0.0) + 1e-9]
        adj_sum = sum(targets[s] - locked.get(s, 0.0) for s in adjustable)
        if adj_sum > 0.0:
            scale = min(1.0, excess / adj_sum)
            for s in adjustable:
                cut = scale * (targets[s] - locked.get(s, 0.0))
                targets[s] = max(locked.get(s, 0.0), targets[s] - cut)
                if cut > 1e-6 and reasons.get(s) == "RISK_ONLY_HOLD":
                    reasons[s] = "BUDGET_TIGHTEN_REDUCE"

    return targets, reasons


def _apply_turn_fraction(
    current: dict[str, float],
    targets: dict[str, float],
    locked: dict[str, float],
    risk_caps: dict[str, float],
    exit_set: set[str],
    eligible_set: set[str],
    stock_cap: float,
    effective_budget: float,
    turn_fraction: float,
) -> dict[str, float]:
    """按 turn_fraction 渐进逼近目标，但绝不延迟强制风控减仓或资格退出。"""
    blended: dict[str, float] = {}
    all_syms = sorted(set(current) | set(targets))
    for s in all_syms:
        cur = current.get(s, 0.0)
        tgt = targets.get(s, 0.0)
        floor_w = min(cur, locked.get(s, 0.0))
        cap_s = min(stock_cap, risk_caps.get(s, stock_cap))
        mandatory_reduce = (
            s not in eligible_set
            or s in exit_set
            or cap_s <= 1e-6
            or (tgt < cur - 1e-9 and cur > cap_s + 1e-6)
        )
        if mandatory_reduce:
            w = max(floor_w, tgt)
        else:
            w = cur + turn_fraction * (tgt - cur)
            w = max(floor_w, min(w, cap_s))
        if w > 1e-9:
            blended[s] = w

    total = sum(blended.values())
    cap_total = min(1.0, effective_budget)
    if total > cap_total + 1e-9:
        excess = total - cap_total
        adjustable = [s for s in sorted(blended) if blended[s] > locked.get(s, 0.0) + 1e-9]
        adj_sum = sum(blended[s] - locked.get(s, 0.0) for s in adjustable)
        if adj_sum > 0.0:
            scale = min(1.0, excess / adj_sum)
            for s in adjustable:
                blended[s] = max(locked.get(s, 0.0), blended[s] - scale * (blended[s] - locked.get(s, 0.0)))
    return blended


def build_premarket_plan(
    *,
    account,
    rebalance_policy,
    plan_portfolio_ready: bool,
    plan_news_integrated: bool,
    plan_news_status: str,
    market_regime: str | None,
    plan_effective_budget: float,
    plan_tightened: bool,
    eligible: list[str] | tuple[str, ...],
    research_universe: list[str] | tuple[str, ...],
    scores: dict[str, float],
    styles: dict[str, str | None],
    plan_category_caps: dict[str, float],
    plan_risk_caps: dict[str, float],
    plan_no_increase: list[str] | tuple[str, ...] | set[str],
    plan_news_exits: list[str] | tuple[str, ...] | set[str],
    is_weekly_rebalance_day: bool = False,
    news_scores: dict[str, float] | None = None,
    max_names: int = MAX_NAMES,
    keep_rank: int = KEEP_RANK,
    stock_cap: float = STOCK_CAP,
    drift_band: float = DRIFT_BAND,
    daily_max_new_entries: int = DAILY_MAX_NEW_ENTRIES,
    daily_min_score_margin: float = DAILY_MIN_SCORE_MARGIN,
    raw_parameters_json: str | None = None,
    require_category: bool = True,
    adv_20d: dict[str, float] | None = None,
    enable_liquidity_guard: bool = ENABLE_LIQUIDITY_GUARD,
    max_adv_participation: float = MAX_ORDER_ADV_PARTICIPATION,
    min_adv_yuan: float = MIN_ADV_YUAN,
) -> dict[str, object]:
    """串联方案 B 开盘前参数校验、账户盘点、模式判定与目标组合草案生成（无状态纯函数）。"""
    del is_weekly_rebalance_day  # 方案 B 每日按最新分平滑调仓，周锚点仅用于股池底座刷新
    init_issues: list[str] = []
    params = parse_initialization_parameters(raw_parameters_json)
    applied_overrides = list(params["applied_overrides"])
    ignored_overrides = list(params["ignored_overrides"])

    if params["present"] and not params["valid_json"]:
        init_issues.append("INIT_PARAMETERS_JSON_INVALID_IGNORED")

    eff_daily_max_new = int(daily_max_new_entries)
    if params["daily_max_new_entries"] is not None:
        eff_daily_max_new = min(eff_daily_max_new, int(params["daily_max_new_entries"]))
    eff_daily_min_margin = float(daily_min_score_margin)
    if params["daily_min_score_margin"] is not None:
        eff_daily_min_margin = max(eff_daily_min_margin, float(params["daily_min_score_margin"]))

    # 1) 合并单股风控约束（Plan ∩ parameters.json，严格只紧不松）
    merged_risk_caps: dict[str, float] = {str(k): float(v) for k, v in (plan_risk_caps or {}).items()}
    merged_no_increase: set[str] = set(plan_no_increase or ())
    merged_exits: set[str] = set(plan_news_exits or ())

    for sym in params["blocked_symbols"]:
        merged_no_increase.add(sym)
    for sym in params["exit_symbols"]:
        merged_risk_caps[sym] = 0.0
        merged_no_increase.add(sym)
        merged_exits.add(sym)
    for sym, cap_val in params["symbol_caps"].items():
        merged_risk_caps[sym] = min(merged_risk_caps[sym], cap_val) if sym in merged_risk_caps else cap_val

    # 2) 账户盘点（含 T+1 锁仓与老仓诊断）
    acct = inspect_opening_account(
        account=account,
        eligible=eligible,
        styles=styles,
        risk_caps=merged_risk_caps,
        exit_symbols=merged_exits,
        stock_cap=stock_cap,
    )
    init_issues.extend(acct["account_issues"])

    # 3) 有效预算合并（Plan 预算 × 组合回撤保险 × 人工收紧 × 锁仓待退风险折减）
    base_budget = max(0.0, min(1.0, float(plan_effective_budget)))
    dd_cap = compute_portfolio_dd_cap(
        params["nav_history"],
        current_nav=acct["opening_nav"] if acct["opening_nav"] > 0.0 else None,
    )
    eff_budget = min(base_budget, dd_cap)
    if dd_cap < 1.0 - 1e-9:
        init_issues.append(f"PORTFOLIO_DD_GUARD_ACTIVE:{dd_cap:.2f}")
    if params["max_budget"] is not None:
        eff_budget = min(eff_budget, float(params["max_budget"]))
    if params["budget_scale"] is not None:
        eff_budget = eff_budget * float(params["budget_scale"])
    eff_budget = max(0.0, min(1.0, eff_budget))

    current_weights: dict[str, float] = acct["current_weights"]
    locked_weights: dict[str, float] = acct["locked_weights"]
    total_locked_weight = sum(locked_weights.values())

    # 风控改进 #3：存在因 T+1/停牌/跌停锁死而无法卖出的“待退风险仓”时，
    # 暂停 BUDGET_TOPUP 并按锁仓待退比例扣减可用预算（保留额外现金缓冲，不低于锁仓总底仓）。
    locked_pending_exit_weight = sum(
        locked_weights.get(s, 0.0) for s in acct["pending_exit_symbols"]
    )
    allow_topup = True
    if locked_pending_exit_weight > 1e-6:
        allow_topup = False
        eff_budget = max(total_locked_weight, eff_budget - locked_pending_exit_weight)
        eff_budget = max(0.0, min(1.0, eff_budget))
        init_issues.append(f"LOCKED_PENDING_EXIT_BUDGET_HAIRCUT:{locked_pending_exit_weight:.4f}")

    # 风控改进 #4：个股流动性冲击护栏（20 日日均成交额 ADV，单位：元，已由真实样例核定）。
    # 仅限制单日新增买入幅度与极度缩量股禁加，绝不触发已有持仓的恐慌强卖。
    opening_equity = float(acct["opening_equity"])
    if enable_liquidity_guard and adv_20d and opening_equity > 0.0:
        for sym in sorted(adv_20d):
            adv_val = _as_finite_float(adv_20d[sym])
            if adv_val is None or adv_val <= 0.0:
                continue
            if adv_val < min_adv_yuan:
                merged_no_increase.add(sym)
                init_issues.append(f"LIQUIDITY_LOW_ADV_NO_INCREASE:{sym}")
                continue
            max_delta_w = (adv_val * max_adv_participation) / opening_equity
            buy_cap = min(stock_cap, current_weights.get(sym, 0.0) + max_delta_w)
            existing_cap = merged_risk_caps.get(sym, stock_cap)
            if sym not in merged_exits and existing_cap > 1e-6 and buy_cap < existing_cap - 1e-6:
                merged_risk_caps[sym] = buy_cap
                init_issues.append(f"LIQUIDITY_ADV_CAP:{sym}:{buy_cap:.4f}")

    effective_tightened = bool(plan_tightened or (eff_budget < base_budget - BUDGET_TIGHTEN_GAP))

    # 新闻降级但因子/股池/市场就绪：按纯 V11 因子正常交易并留审计记录
    if plan_portfolio_ready and (not plan_news_integrated or plan_news_status != "NEWS_READY"):
        init_issues.append(f"NEWS_DEGRADED_TRADING_WITH_FACTORS_ONLY:{plan_news_status}")

    # 4) 按方案 B 判定当日调仓模式
    remaining_rebalances = int(getattr(rebalance_policy, "remaining_rebalances", 0))
    max_rebalances_per_day = int(getattr(rebalance_policy, "max_rebalances_per_day", 0))
    min_interval_minutes = int(getattr(rebalance_policy, "min_interval_minutes", 0))
    current_total_weight = sum(current_weights.values())

    mode, mode_reasons, mode_ignored = determine_rebalance_mode(
        portfolio_ready=plan_portfolio_ready,
        equity_ok=acct["equity_ok"],
        remaining_rebalances=remaining_rebalances,
        stale_symbols=acct["stale_symbols"],
        current_total_weight=current_total_weight,
        effective_budget=eff_budget,
        has_positions=bool(current_weights),
        manual_trading_enabled=params["trading_enabled"],
        mode_override=params["rebalance_mode_override"],
    )
    ignored_overrides.extend(mode_ignored)

    # 5) 构造盘前目标组合草案（不含盘中实时停牌/涨跌停/方向许可，由第三部分二次校验）
    eligible_set = set(eligible)
    if params["turn_fraction"] is not None:
        turn_fraction = float(params["turn_fraction"])
    elif (
        mode == "DAILY_BUILD"
        and current_total_weight < INITIAL_BUILD_CURRENT_MAX
        and eff_budget > INITIAL_BUILD_HIGH_BUDGET_THRESHOLD
    ):
        # 已确认业务规则：高预算（>50%）首日先建 60% × effective_budget，次日自动补齐至 100%；
        # 弱市预算（≤50%）保持 turn_fraction=1.0 一日建到位。
        turn_fraction = INITIAL_BUILD_FIRST_DAY_FRACTION
        init_issues.append(f"INITIAL_HIGH_BUDGET_STAGED_BUILD:{turn_fraction:.2f}")
    else:
        turn_fraction = 1.0

    category_caps_eff = dict(plan_category_caps) if plan_category_caps else dict(
        CATEGORY_CAP.get(market_regime or "FLAT", CATEGORY_CAP["FLAT"])
    )
    exec_params = {
        "max_names": int(max_names),
        "stock_cap": float(stock_cap),
        "industry_cap": INDUSTRY_CAP,
        "category_cap": category_caps_eff,
        "overheat": STOCK_OVERHEAT_5D,
        "keep_rank": int(keep_rank),
        "drift_band": float(drift_band),
    }

    approved_new_entries: list[str] = []
    if mode == "HOLD_ONLY":
        raw_targets = dict(current_weights)
        draft_reasons = {s: "HOLD_ONLY_MODE" for s in sorted(current_weights)}
    elif mode == "RISK_ONLY":
        raw_targets, draft_reasons = _build_risk_only_targets(
            current=current_weights,
            locked=locked_weights,
            eligible_set=eligible_set,
            exit_set=merged_exits,
            risk_caps=merged_risk_caps,
            effective_budget=eff_budget,
            stock_cap=stock_cap,
        )
    elif mode == "DAILY_BUILD":
        raw_targets, draft_reasons = build_targets(
            regime=market_regime,
            scores=scores,
            universe=eligible,
            research=research_universe,
            styles=styles,
            industries=None,
            current=current_weights,
            locked=locked_weights,
            can_buy=eligible,
            risk_caps=merged_risk_caps,
            no_increase=merged_no_increase,
            tightened=effective_tightened,
            budget=eff_budget,
            params=exec_params,
            require_category=require_category,
            require_industry=False,
            allow_topup=allow_topup,
        )
        approved_new_entries = [s for s, w in raw_targets.items() if w > 1e-6 and current_weights.get(s, 0.0) <= 1e-6]
        if turn_fraction < 1.0 - 1e-9:
            raw_targets = _apply_turn_fraction(
                current=current_weights,
                targets=raw_targets,
                locked=locked_weights,
                risk_caps=merged_risk_caps,
                exit_set=merged_exits,
                eligible_set=eligible_set,
                stock_cap=stock_cap,
                effective_budget=eff_budget,
                turn_fraction=turn_fraction,
            )
    else:  # DAILY_CAPPED
        raw_targets, draft_reasons, approved_new_entries = build_daily_capped_targets(
            regime=market_regime,
            scores=scores,
            universe=eligible,
            research=research_universe,
            styles=styles,
            current=current_weights,
            locked=locked_weights,
            can_buy=eligible,
            risk_caps=merged_risk_caps,
            no_increase=merged_no_increase,
            exit_set=merged_exits,
            news_scores=news_scores,
            tightened=effective_tightened,
            budget=eff_budget,
            params=exec_params,
            require_category=require_category,
            allow_topup=allow_topup,
            daily_max_new_entries=eff_daily_max_new,
            daily_min_score_margin=eff_daily_min_margin,
        )
        if turn_fraction < 1.0 - 1e-9:
            raw_targets = _apply_turn_fraction(
                current=current_weights,
                targets=raw_targets,
                locked=locked_weights,
                risk_caps=merged_risk_caps,
                exit_set=merged_exits,
                eligible_set=eligible_set,
                stock_cap=stock_cap,
                effective_budget=eff_budget,
                turn_fraction=turn_fraction,
            )

    # 清洗零权尘埃并做最终权重和 <= 1.0 保护
    draft_target_weights = {
        s: round(float(w), 6)
        for s, w in sorted(raw_targets.items())
        if math.isfinite(w) and w > 1e-6
    }
    total_w = sum(draft_target_weights.values())
    if total_w > 1.0:
        scale_down = 1.0 / total_w
        draft_target_weights = {
            s: math.floor(w * scale_down * 1_000_000) / 1_000_000
            for s, w in draft_target_weights.items()
        }
        draft_target_weights = {s: w for s, w in draft_target_weights.items() if w > 1e-6}
        init_issues.append("DRAFT_WEIGHTS_NORMALIZED_TO_ONE")

    # 仅保留持仓 + 目标 + 部分前排解释，避免 State 映射突破 256 项上限
    relevant_syms = list(dict.fromkeys(
        sorted(current_weights) + sorted(draft_target_weights) + sorted(draft_reasons)
    ))[:200]
    draft_reasons_trimmed = {s: draft_reasons[s] for s in relevant_syms if s in draft_reasons}

    all_delta_syms = set(current_weights) | set(draft_target_weights)
    has_actionable_delta = mode != "HOLD_ONLY" and any(
        abs(draft_target_weights.get(s, 0.0) - current_weights.get(s, 0.0)) > 1e-4
        for s in all_delta_syms
    )
    # 方案 B 静默防噪音：若经 DRIFT_BAND 与日频上限裁剪后无实质变动，直接降为 HOLD_ONLY 不发单
    if mode == "DAILY_CAPPED" and not has_actionable_delta:
        mode = "HOLD_ONLY"
        mode_reasons.append("DAILY_NO_MATERIAL_DELTA")
    trading_enabled = mode != "HOLD_ONLY"

    return {
        "trading_enabled": trading_enabled,
        "rebalance_mode": mode,
        "mode_reasons": mode_reasons,
        "has_actionable_delta": has_actionable_delta,
        "effective_budget": round(eff_budget, 6),
        "dd_cap": round(dd_cap, 6),
        "effective_tightened": effective_tightened,
        "turn_fraction": round(turn_fraction, 6),
        "daily_max_new_entries": eff_daily_max_new,
        "daily_min_score_margin": round(eff_daily_min_margin, 6),
        "approved_new_entries": sorted(approved_new_entries)[:50],
        "category_caps": {str(k): round(float(v), 6) for k, v in sorted(category_caps_eff.items())},
        "require_category": bool(require_category),
        "max_names": int(max_names),
        "keep_rank": int(keep_rank),
        "stock_cap": round(float(stock_cap), 6),
        "drift_band": round(float(drift_band), 6),
        "max_rebalances_today": max_rebalances_per_day,
        "remaining_rebalances_at_init": remaining_rebalances,
        "min_interval_minutes": min_interval_minutes,
        "opening_equity": round(acct["opening_equity"], 4),
        "opening_nav": round(acct["opening_nav"], 6),
        "opening_cash": round(acct["opening_cash"], 4),
        "opening_cash_weight": round(acct["opening_cash_weight"], 6),
        "opening_positions": {s: round(w, 6) for s, w in sorted(current_weights.items())[:250]},
        "locked_weights": {s: round(w, 6) for s, w in sorted(locked_weights.items())[:250]},
        "out_of_universe_positions": acct["out_of_universe"][:250],
        "missing_style_positions": acct["missing_style_positions"][:250],
        "pending_exit_symbols": acct["pending_exit_symbols"][:250],
        "draft_target_weights": draft_target_weights,
        "draft_reasons": draft_reasons_trimmed,
        "effective_risk_caps": {s: round(float(v), 6) for s, v in sorted(merged_risk_caps.items())},
        "effective_no_increase": sorted(merged_no_increase),
        "effective_exits": sorted(merged_exits),
        "applied_overrides": applied_overrides[:100],
        "ignored_overrides": list(dict.fromkeys(ignored_overrides))[:100],
        "init_issues": list(dict.fromkeys(init_issues))[:200],
    }
