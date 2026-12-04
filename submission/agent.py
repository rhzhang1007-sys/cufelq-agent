"""CUFEL-Q* 主 Agent（第一部分夜间研究、第二部分开盘前方案 B 初始化与第三部分 09:35 盘中执行均已全链路接通）。"""
from __future__ import annotations

import json
import time as clock_time
from datetime import datetime
from pathlib import Path

import pandas as pd
from pydantic import Field
from arena_sdk.agent import ArenaAgent, ExecutionContext, ExecutionInitializationContext, StrategyContext
from arena_sdk.exchange import INITIALIZATION_PARAMETERS_PATH, PLANNING_FEEDBACK_PATH, PLANNING_MESSAGE_PATH
from arena_sdk.execution import ExecutionResult
from arena_sdk.market import MarketUpdateBatch
from arena_sdk.payload import ArenaStruct, DailyPlan, ExecutionState

if __package__:
    from .stock_pool import CSI500, POOL, STYLE, PoolDataError, attach_event_candidates, build_classified_pool
    from .factors import (
        FACTOR_VERSION,
        build_adjusted_open_panel,
        build_adjusted_panels,
        combine_with_news,
        compute_moneyflow_factors,
        compute_raw_factors,
        fetch_csmar_fundamentals,
        score_universe,
    )
    from .news import (
        VERSION as NEWS_VERSION,
        IntegrationPolicy,
        run_course_news_study,
    )
    from .portfolio import (
        DAILY_MAX_NEW_ENTRIES,
        DAILY_MIN_SCORE_MARGIN,
        DRIFT_BAND,
        KEEP_RANK,
        MAX_NAMES,
        PORTFOLIO_VERSION,
        STOCK_CAP,
        build_premarket_plan,
        compute_adv_20d,
        compute_stock_risk_controls,
        evaluate_intraday_decision,
        resolve_market_state,
    )
else:  # arena selfcheck 直接从 submission 目录加载 agent.py
    from stock_pool import CSI500, POOL, STYLE, PoolDataError, attach_event_candidates, build_classified_pool
    from factors import (
        FACTOR_VERSION,
        build_adjusted_open_panel,
        build_adjusted_panels,
        combine_with_news,
        compute_moneyflow_factors,
        compute_raw_factors,
        fetch_csmar_fundamentals,
        score_universe,
    )
    from news import (
        VERSION as NEWS_VERSION,
        IntegrationPolicy,
        run_course_news_study,
    )
    from portfolio import (
        DAILY_MAX_NEW_ENTRIES,
        DAILY_MIN_SCORE_MARGIN,
        DRIFT_BAND,
        KEEP_RANK,
        MAX_NAMES,
        PORTFOLIO_VERSION,
        STOCK_CAP,
        build_premarket_plan,
        compute_adv_20d,
        compute_stock_risk_controls,
        evaluate_intraday_decision,
        resolve_market_state,
    )


NEWS_INTEGRATION_POLICY = IntegrationPolicy()
NEWS_ADJUSTMENT_WEIGHT = NEWS_INTEGRATION_POLICY.news_adjustment_cap_z
NEWS_POSITIVE_SCALE = NEWS_INTEGRATION_POLICY.positive_news_scale
NEWS_CANDIDATE_POSITIVE_SCALE = NEWS_INTEGRATION_POLICY.candidate_positive_scale
NEWS_NEGATIVE_SCALE = NEWS_INTEGRATION_POLICY.negative_news_scale


class StockStyle(ArenaStruct):
    symbol: str = ""
    name: str = ""
    source_pool: str = ""
    instrument_type: str | None = None
    instrument_label: str | None = None
    fund_style: str | None = None
    dividend_status: str = "DATA_PENDING"
    type_status: str = "DATA_PENDING"
    type_issues: list[str] = Field(default_factory=list)
    scope_eligible: bool = False
    instrument_evidence_json: str = "{}"
    data_status: str = "DATA_PENDING"
    style: str | None = None
    style_label: str | None = None
    downside_beta: float | None = None
    downside_beta_percentile: float | None = None
    volatility: float | None = None
    volatility_percentile: float | None = None
    down_sessions: int = 0
    reference_count: int = 0
    issues: list[str] = Field(default_factory=list)


class Plan(DailyPlan):
    schema_version: str = "v11-research-plan-v2"
    rule_version: str = STYLE.version
    factor_version: str = FACTOR_VERSION
    news_version: str = NEWS_VERSION
    portfolio_version: str = PORTFOLIO_VERSION
    generated_at: datetime | None = None
    style_price_date: str = ""
    style_snapshot_date: str = ""
    status: str = "RESEARCH_DATA_PENDING"
    trading_date: str = ""
    data_cutoff: str = ""
    price_date: str = ""
    snapshot_date: str = ""
    weekly_anchor_date: str = ""
    is_weekly_rebalance_day: bool = False
    planning_note: str = ""

    # E 约 500 项，超过 SDK 单集合 256 项上限，用逗号串/紧凑 JSON 传递
    eligible_csv: str = ""
    eligible_count: int = 0
    base_pool: tuple[str, ...] = ()
    reserve_pool: tuple[str, ...] = ()
    event_candidates: tuple[str, ...] = ()
    daily_research_universe: tuple[str, ...] = ()
    stock_styles: list[StockStyle] = Field(default_factory=list)
    styles_by_symbol_json: str = "{}"
    weekly_replay_json: str = "[]"
    replay_weeks: int = POOL.replay_weeks
    eligibility_issues_json: str = "{}"
    defensive_threshold: float = STYLE.defensive_percentile
    high_risk_threshold: float = STYLE.high_risk_percentile
    reference_min_fraction: float = STYLE.min_reference_fraction
    request_count: int = 0
    issues: list[str] = Field(default_factory=list)

    # 第一部分接通的 V11 市场状态、连续预算、因子与新闻综合排名、合并风控
    market_regime: str | None = None
    prev_market_regime: str | None = None
    regime_changed: bool = False
    regime_tightened: bool = False
    raw_budget: float = 0.0
    effective_budget: float = 0.0
    overheat_cap_tag: str = "NONE"
    max_names: int = MAX_NAMES
    keep_rank: int = KEEP_RANK
    stock_cap: float = STOCK_CAP
    drift_band: float = DRIFT_BAND
    daily_max_new_entries: int = DAILY_MAX_NEW_ENTRIES
    daily_min_score_margin: float = DAILY_MIN_SCORE_MARGIN
    category_caps: dict[str, float] = Field(default_factory=dict)
    industry_limits_applied: bool = False

    ranked_symbols: tuple[str, ...] = ()
    factor_scores: dict[str, float] = Field(default_factory=dict)
    news_scores: dict[str, float] = Field(default_factory=dict)
    composite_scores: dict[str, float] = Field(default_factory=dict)
    news_weight: float = NEWS_ADJUSTMENT_WEIGHT
    weights_used: dict[str, float] = Field(default_factory=dict)
    all_scores_json: str = "{}"
    all_news_scores_json: str = "{}"
    factor_coverage_json: str = "{}"

    # 新闻覆盖与独立风控摘要（不写入墙钟微差浮点，保证 fresh_instance 字节级确定性）
    news_status: str = "NEWS_NOT_RUN"
    news_method: str = ""
    news_coverage_json: str = "{}"
    news_exit_json: str = "[]"
    news_watch_json: str = "[]"
    news_carryover_json: str = "{}"

    # 合并后的单股风控、流动性与昨收真实价参照（紧凑 JSON 避免超 256 项限制）
    risk_caps_json: str = "{}"
    no_increase_json: str = "[]"
    risk_reasons_json: str = "{}"
    adv_20d_json: str = "{}"
    prev_closes_json: str = "{}"

    # 状态与边界声明
    portfolio_ready: bool = False
    news_integrated: bool = False
    instrument_scope: str = "CSI500_STOCKS_ONLY"
    etf_new_positions_allowed: bool = False
    category_limits_applied: bool = False
    target_weights: dict[str, float] = Field(default_factory=dict)


class State(ExecutionState):
    # 1) 研究衔接与当日生效执行配置（方案 B：日频限额平滑调仓）
    schema_version: str = "v11-execution-state-v3"
    initialized_at: datetime | None = None
    trading_date: str = ""
    research_status: str = "RESEARCH_DATA_PENDING"
    portfolio_ready: bool = False
    news_integrated: bool = False
    is_weekly_rebalance_day: bool = False
    market_regime: str | None = None
    trading_enabled: bool = False
    rebalance_mode: str = "HOLD_ONLY"
    mode_reasons: list[str] = Field(default_factory=list)
    has_actionable_delta: bool = False
    effective_budget: float = 0.0
    dd_cap: float = 1.0
    effective_tightened: bool = False
    turn_fraction: float = 1.0
    daily_max_new_entries: int = DAILY_MAX_NEW_ENTRIES
    daily_min_score_margin: float = DAILY_MIN_SCORE_MARGIN
    approved_new_entries: list[str] = Field(default_factory=list)
    category_caps: dict[str, float] = Field(default_factory=dict)
    require_category: bool = True
    max_names: int = MAX_NAMES
    keep_rank: int = KEEP_RANK
    stock_cap: float = STOCK_CAP
    drift_band: float = DRIFT_BAND
    max_rebalances_today: int = 0
    remaining_rebalances_at_init: int = 0
    min_interval_minutes: int = 0
    decision_interval_minutes: int = 5
    applied_overrides: list[str] = Field(default_factory=list)
    ignored_overrides: list[str] = Field(default_factory=list)
    init_issues: list[str] = Field(default_factory=list)

    # 2) 开盘账户快照与老仓诊断
    opening_equity: float = 0.0
    opening_nav: float = 0.0
    opening_cash: float = 0.0
    opening_cash_weight: float = 1.0
    opening_positions: dict[str, float] = Field(default_factory=dict)
    locked_weights: dict[str, float] = Field(default_factory=dict)
    out_of_universe_positions: list[str] = Field(default_factory=list)
    missing_style_positions: list[str] = Field(default_factory=list)
    pending_exit_symbols: list[str] = Field(default_factory=list)

    # 3) 盘前目标组合草案与合并风控（大集合走紧凑 JSON，避免突破 256 项上限）
    draft_target_weights: dict[str, float] = Field(default_factory=dict)
    draft_reasons: dict[str, str] = Field(default_factory=dict)
    effective_risk_caps_json: str = "{}"
    effective_no_increase_json: str = "[]"
    effective_exits_json: str = "[]"

    # 4) 第三部分 on_market_update 盘中执行与反馈闭环追踪状态
    observations: int = 0
    first_decision_at: datetime | None = None
    day_rebalance_done: bool = False
    rebalance_submitted_count: int = 0
    rebalance_executed_count: int = 0
    rebalance_rejected_count: int = 0
    last_submitted_weights: dict[str, float] = Field(default_factory=dict)
    last_executed_weights: dict[str, float] = Field(default_factory=dict)
    last_feedback_status: str | None = None
    last_rejection_code: str | None = None
    last_feedback_request_id: str = ""
    last_submit_kind: str = ""
    cooldown_rounds: int = 0
    extra_cash_buffer: float = 0.0
    pending_request_in_flight: bool = False
    day_halted: bool = False
    last_intraday_note: str = ""
    gaps_seen: int = 0
    suspensions_seen: int = 0
    last_closes: dict[str, float] = Field(default_factory=dict)


def get_eligible(plan: Plan) -> list[str]:
    return plan.eligible_csv.split(",") if plan.eligible_csv else []


def _read_optional_planning_message() -> str:
    path = Path(PLANNING_MESSAGE_PATH)
    if not path.is_file():
        return ""
    try:
        # 平台 MD 上限 64 KiB；完整读取供跨日接力解析，写入 Plan 摘要时另行截断。
        return path.read_text(encoding="utf-8").strip()[:65536]
    except OSError:
        return ""


def _read_optional_init_parameters() -> str | None:
    path = Path(INITIALIZATION_PARAMETERS_PATH)
    if not path.is_file():
        return None
    try:
        # 平台 JSON 上限 256 KiB；按不受信任数据传给 portfolio.parse_initialization_parameters。
        return path.read_text(encoding="utf-8")[:262144]
    except OSError:
        return None


def _parse_plan_json(raw: object, fallback):
    if not isinstance(raw, str) or not raw:
        return fallback
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, type(fallback)) else fallback
    except Exception:
        return fallback


def _benchmark_close_series(benchmark: pd.DataFrame | None) -> pd.Series:
    if benchmark is None or benchmark.empty or "close" not in benchmark.columns:
        return pd.Series(dtype=float)
    df = benchmark[benchmark["symbol"] == CSI500].copy() if "symbol" in benchmark.columns else benchmark.copy()
    if df.empty:
        return pd.Series(dtype=float)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).drop_duplicates(subset=["trading_date"]).sort_values("trading_date")
    return pd.Series(df["close"].to_numpy(dtype=float), index=df["trading_date"].tolist())


def _compact_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _extract_raw_prev_closes(bars: pd.DataFrame | None, eligible: list[str] | tuple[str, ...]) -> dict[str, float]:
    """提取最新已收盘交易日的真实未复权收盘价，供盘中与实时真实价对齐计算日内涨跌幅。"""
    if bars is None or bars.empty or not {"symbol", "trading_date", "close"}.issubset(bars.columns):
        return {}
    elig_set = set(eligible)
    df = bars[bars["symbol"].isin(elig_set)][["symbol", "trading_date", "close"]].copy()
    if df.empty:
        return {}
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0.0]
    if df.empty:
        return {}
    df = df.sort_values(["symbol", "trading_date"]).drop_duplicates(subset=["symbol"], keep="last")
    return {str(row["symbol"]): round(float(row["close"]), 4) for _, row in df.iterrows()}


def _merge_risk_controls(
    tech_risk: tuple[dict[str, float], set[str], dict[str, list[str]]] | None,
    news_risk_decisions: dict | None,
    manual_risk_caps: dict[str, float] | None = None,
    manual_exit_symbols: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, float], set[str], dict[str, list[str]], list[str], list[str]]:
    """合并技术风控、新闻独立硬风控与夜间人工风控（WATCH 仅观察，不收紧仓位上限）。"""
    risk_caps: dict[str, float] = {}
    no_increase: set[str] = set()
    reasons: dict[str, list[str]] = {}
    news_exits: list[str] = []
    news_watches: list[str] = []

    if tech_risk is not None:
        rc, ni, rr = tech_risk
        for sym, cap in rc.items():
            risk_caps[sym] = float(cap)
        no_increase |= set(ni)
        for sym, rlist in rr.items():
            reasons.setdefault(sym, []).extend(rlist)

    for sym, dec in (news_risk_decisions or {}).items():
        action = dec.get("action", "NONE")
        if action == "WATCH":
            news_watches.append(sym)
            reasons.setdefault(sym, []).append("NEWS_WATCH_ONLY")
        elif action in ("CAP_POSITION", "NO_INCREASE", "EXIT_WHEN_SELLABLE"):
            cap = float(dec.get("max_weight", STOCK_CAP))
            risk_caps[sym] = min(risk_caps[sym], cap) if sym in risk_caps else cap
            if dec.get("block_new") or action in ("NO_INCREASE", "EXIT_WHEN_SELLABLE"):
                no_increase.add(sym)
            if action == "EXIT_WHEN_SELLABLE":
                risk_caps[sym] = 0.0
                news_exits.append(sym)
            reasons.setdefault(sym, []).append(f"NEWS_{action}")

    for sym, cap in (manual_risk_caps or {}).items():
        c = float(cap)
        risk_caps[sym] = min(risk_caps[sym], c) if sym in risk_caps else c
        reasons.setdefault(sym, []).append("MANUAL_PLANNING_RISK_CAP")

    for sym in (manual_exit_symbols or ()):
        risk_caps[sym] = 0.0
        no_increase.add(sym)
        news_exits.append(sym)
        reasons.setdefault(sym, []).append("MANUAL_PLANNING_EXIT")

    return risk_caps, no_increase, reasons, sorted(set(news_exits)), sorted(set(news_watches))


def to_plan(
    result: dict,
    *,
    market_state: dict | None = None,
    factor_result: dict | None = None,
    news_study: dict | None = None,
    stock_risk: tuple[dict[str, float], set[str], dict[str, list[str]]] | None = None,
    adv_20d: dict[str, float] | None = None,
    prev_closes: dict[str, float] | None = None,
    generated_at: datetime | None = None,
    planning_note: str = "",
    extra_issues: list[str] | None = None,
    news_weight: float = NEWS_ADJUSTMENT_WEIGHT,
    positive_news_scale: float = NEWS_POSITIVE_SCALE,
    candidate_positive_scale: float = NEWS_CANDIDATE_POSITIVE_SCALE,
    negative_news_scale: float = NEWS_NEGATIVE_SCALE,
) -> Plan:
    base, reserve, candidates = (result[k] for k in ("base_pool", "reserve_pool", "event_candidates"))
    scoped = list(dict.fromkeys(base + reserve + candidates))[:250]
    rows = []
    fields = set(StockStyle.model_fields) - {"source_pool", "instrument_evidence_json"}
    for stock in scoped:
        source = result["classifications"][stock]
        record = {k: source[k] for k in fields if k in source}
        rows.append(StockStyle(
            **record,
            source_pool="BASE" if stock in base else ("EVENT" if stock in candidates else "RESERVE"),
            instrument_evidence_json=_compact_json(source["instrument_evidence"]),
        ))
    pending = [
        s for s in base + candidates
        if result["classifications"][s]["data_status"] != "READY"
        or result["classifications"][s]["type_status"] != "READY"
    ]
    styles_compact = {
        sym: {
            "style": row.get("style"),
            "data_status": row.get("data_status"),
            "scope_eligible": bool(row.get("scope_eligible")),
        }
        for sym, row in result["classifications"].items()
    }

    issues = list(result.get("data_issues", []))
    if extra_issues:
        issues.extend(extra_issues)

    # 1) 市场状态与预算
    regime = None
    prev_regime = None
    regime_changed = False
    tightened = False
    raw_budget = 0.0
    effective_budget = 0.0
    overheat_tag = "NONE"
    max_names = MAX_NAMES
    keep_rank = KEEP_RANK
    stock_cap = STOCK_CAP
    drift_band = DRIFT_BAND
    category_caps: dict[str, float] = {}
    category_limits_applied = False
    market_ready = False

    if market_state is not None:
        regime = market_state.get("regime")
        prev_regime = market_state.get("prev_regime")
        regime_changed = bool(market_state.get("regime_changed"))
        tightened = bool(market_state.get("tightened"))
        raw_budget = float(market_state.get("raw_budget", 0.0))
        effective_budget = float(market_state.get("effective_budget", 0.0))
        overheat_tag = str(market_state.get("overheat_cap_tag", "NONE"))
        exec_params = market_state.get("exec_params") or {}
        max_names = int(exec_params.get("max_names", MAX_NAMES))
        keep_rank = int(exec_params.get("keep_rank", KEEP_RANK))
        stock_cap = float(exec_params.get("stock_cap", STOCK_CAP))
        drift_band = float(exec_params.get("drift_band", DRIFT_BAND))
        category_caps = {str(k): float(v) for k, v in (exec_params.get("category_cap") or {}).items()}
        market_ready = market_state.get("status") == "READY" and regime is not None
        category_limits_applied = bool(market_ready and category_caps)

    # 2) 新闻研究摘要
    news_integrated = news_study is not None
    news_status = "NEWS_NOT_RUN"
    news_method = ""
    news_coverage_json = "{}"
    news_carryover_json = "{}"
    stock_news_map: dict[str, float] = {}
    news_risk_decisions: dict = {}
    manual_risk_caps: dict[str, float] = {}
    manual_exit_symbols: list[str] = []

    if news_study is not None:
        news_status = str(news_study.get("status", "NEWS_DEGRADED"))
        news_method = str(news_study.get("method", ""))
        stock_news_map = {str(k): float(v) for k, v in (news_study.get("stock_news_map") or {}).items()}
        news_risk_decisions = news_study.get("risk_decisions") or {}
        manual_risk_caps = news_study.get("manual_risk_caps") or {}
        manual_exit_symbols = list(news_study.get("manual_exit_symbols") or ())
        cov = news_study.get("coverage") or {}
        fm = news_study.get("fetch_meta") or {}
        lrm = news_study.get("long_risk_meta") or {}
        cin = news_study.get("carryover_in") or {}
        news_coverage_json = _compact_json({
            "window": news_study.get("window") or {},
            "source_complete": fm.get("source_complete"),
            "body_complete": fm.get("body_complete"),
            "body_degraded_dates": fm.get("body_degraded_dates") or [],
            "failed_dates": fm.get("failed_dates") or [],
            "total_records": fm.get("total_records", 0),
            "visible_documents": cov.get("visible_documents", 0),
            "matching_documents": cov.get("matching_documents", 0),
            "llm_acknowledged_documents": cov.get("llm_acknowledged_documents", 0),
            "carried_over_skipped_documents": cov.get("carried_over_skipped_documents", 0),
            "unreviewed_count": len(cov.get("unreviewed_document_ids") or []),
            "rule_scanned_documents": cov.get("rule_scanned_documents", 0),
            "long_risk_scanned_days": lrm.get("scanned_days", 0),
            "long_risk_candidate_hits": lrm.get("candidate_risk_hits", 0),
            "long_risk_body_days": lrm.get("body_fetched_days") or [],
            "carryover_in": cin,
        })
        cout = news_study.get("carryover_out") or {}
        if cout:
            raw_co = _compact_json(cout)
            if len(raw_co.encode("utf-8")) <= 12288:
                news_carryover_json = raw_co
        issues.extend(news_study.get("issues") or [])

    # 3) 合并技术风控 + 新闻硬风控 + 夜间人工风控
    merged_rc, merged_ni, merged_rr, news_exits, news_watches = _merge_risk_controls(
        stock_risk, news_risk_decisions, manual_risk_caps, manual_exit_symbols,
    )
    risk_caps_json = _compact_json({s: round(float(v), 6) for s, v in merged_rc.items()})
    no_increase_json = _compact_json(sorted(merged_ni))
    risk_reasons_json = _compact_json(merged_rr)
    news_exit_json = _compact_json(news_exits)
    news_watch_json = _compact_json(news_watches)

    # 4) 因子评分 + 新闻调整合成综合排名（先 W+C 共同打分，再按综合分排序）
    ranked_symbols: tuple[str, ...] = ()
    factor_scores: dict[str, float] = {}
    news_scores_scoped: dict[str, float] = {}
    composite_scores: dict[str, float] = {}
    weights_used: dict[str, float] = {}
    all_scores_json = "{}"
    factor_coverage_json = "{}"
    factors_ready = False

    if factor_result is not None:
        raw_scores = factor_result.get("scores") or {}
        all_raw_scores = factor_result.get("all_scores") or {}
        if news_integrated:
            combined_scoped = combine_with_news(
                raw_scores,
                stock_news_map,
                news_weight=news_weight,
                positive_scale=positive_news_scale,
                negative_scale=negative_news_scale,
                candidate_positive_scale=candidate_positive_scale,
                event_candidates=candidates,
            )
            combined_all = combine_with_news(
                all_raw_scores,
                stock_news_map,
                news_weight=news_weight,
                positive_scale=positive_news_scale,
                negative_scale=negative_news_scale,
                candidate_positive_scale=candidate_positive_scale,
                event_candidates=candidates,
            )
        else:
            combined_scoped = dict(raw_scores)
            combined_all = dict(all_raw_scores)

        ranked_list = sorted(combined_scoped, key=lambda s: (-combined_scoped[s], s))[:250]
        ranked_symbols = tuple(ranked_list)
        factor_scores = {s: round(float(raw_scores[s]), 6) for s in ranked_list if s in raw_scores}
        news_scores_scoped = {
            s: round(float(stock_news_map[s]), 6) for s in ranked_list if s in stock_news_map
        }
        composite_scores = {s: round(float(combined_scoped[s]), 6) for s in ranked_list}
        weights_used = {str(k): float(v) for k, v in (factor_result.get("weights_used") or {}).items()}
        all_scores_compact = {s: round(float(v), 6) for s, v in combined_all.items()}
        all_scores_json = _compact_json(all_scores_compact)
        cov_payload = {
            "factor_coverage": factor_result.get("factor_coverage") or {},
            "neutralization": factor_result.get("neutralization_info") or {},
            "missing_policy": factor_result.get("missing_policy", "renormalize"),
            "missing_count": len(factor_result.get("missing_factors") or {}),
        }
        factor_coverage_json = _compact_json(cov_payload)
        factors_ready = bool(ranked_symbols)

    pool_ready = bool(base and not pending)
    portfolio_ready = bool(pool_ready and market_ready and factors_ready)

    return Plan(
        generated_at=generated_at,
        status="RESEARCH_READY" if pool_ready else "RESEARCH_DATA_PENDING",
        trading_date=result["trading_date"],
        data_cutoff=result["data_cutoff"],
        price_date=result["price_date"],
        snapshot_date=result["snapshot_date"],
        weekly_anchor_date=str(result.get("weekly_anchor_date", "")),
        is_weekly_rebalance_day=bool(result.get("is_weekly_rebalance_day", False)),
        planning_note=planning_note,
        eligible_csv=",".join(result["eligible"]),
        eligible_count=len(result["eligible"]),
        base_pool=tuple(base),
        reserve_pool=tuple(reserve),
        event_candidates=tuple(candidates),
        daily_research_universe=tuple(result["daily_research_universe"]),
        stock_styles=rows,
        styles_by_symbol_json=_compact_json(styles_compact),
        weekly_replay_json=_compact_json(result["weekly_replay"]),
        replay_weeks=result["replay_weeks"],
        eligibility_issues_json=_compact_json(result["eligibility_issues"]),
        rule_version=result["parameters"]["style"]["version"],
        style_price_date=result["style_price_date"],
        style_snapshot_date=result["style_snapshot_date"],
        defensive_threshold=result["parameters"]["style"]["defensive_percentile"],
        high_risk_threshold=result["parameters"]["style"]["high_risk_percentile"],
        reference_min_fraction=result["parameters"]["style"]["min_reference_fraction"],
        request_count=result["request_count"],
        issues=list(dict.fromkeys(issues))[:250],
        market_regime=regime,
        prev_market_regime=prev_regime,
        regime_changed=regime_changed,
        regime_tightened=tightened,
        raw_budget=raw_budget,
        effective_budget=effective_budget,
        overheat_cap_tag=overheat_tag,
        max_names=max_names,
        keep_rank=keep_rank,
        stock_cap=stock_cap,
        drift_band=drift_band,
        daily_max_new_entries=DAILY_MAX_NEW_ENTRIES,
        daily_min_score_margin=DAILY_MIN_SCORE_MARGIN,
        category_caps=category_caps,
        industry_limits_applied=False,
        ranked_symbols=ranked_symbols,
        factor_scores=factor_scores,
        news_scores=news_scores_scoped,
        composite_scores=composite_scores,
        news_weight=news_weight,
        weights_used=weights_used,
        all_scores_json=all_scores_json,
        all_news_scores_json=_compact_json({str(k): round(float(v), 6) for k, v in sorted(stock_news_map.items())}),
        factor_coverage_json=factor_coverage_json,
        news_status=news_status,
        news_method=news_method,
        news_coverage_json=news_coverage_json,
        news_exit_json=news_exit_json,
        news_watch_json=news_watch_json,
        news_carryover_json=news_carryover_json,
        risk_caps_json=risk_caps_json,
        no_increase_json=no_increase_json,
        risk_reasons_json=risk_reasons_json,
        adv_20d_json=_compact_json({str(s): round(float(v), 2) for s, v in sorted((adv_20d or {}).items())}),
        prev_closes_json=_compact_json({str(s): round(float(v), 4) for s, v in sorted((prev_closes or {}).items())}),
        portfolio_ready=portfolio_ready,
        news_integrated=news_integrated,
        category_limits_applied=category_limits_applied,
        target_weights={},
    )


def feedback_text(plan: Plan) -> str:
    risk_caps = json.loads(plan.risk_caps_json) if plan.risk_caps_json else {}
    no_inc = json.loads(plan.no_increase_json) if plan.no_increase_json else []
    news_exits = json.loads(plan.news_exit_json) if plan.news_exit_json else []
    news_watches = json.loads(plan.news_watch_json) if plan.news_watch_json else []
    news_cov = json.loads(plan.news_coverage_json) if plan.news_coverage_json else {}
    adv_map = json.loads(plan.adv_20d_json) if plan.adv_20d_json else {}
    lines = [
        "# 夜间研究报告（V11 股池 + 因子 + 新闻 + 市场预算）",
        "",
        f"- 交易日：{plan.trading_date}（{'周更底池刷新日' if plan.is_weekly_rebalance_day else '日常限额平滑调仓日'}；本周底池锚点：{plan.weekly_anchor_date or '—'}）",
        f"- 数据截止：{plan.data_cutoff}；完整行情：{plan.price_date}；成分快照：{plan.snapshot_date}",
        f"- 研究状态：{plan.status}；组合就绪：{plan.portfolio_ready}；新闻已接入：{plan.news_integrated}（{plan.news_status} / {plan.news_method or '—'}）",
        f"- 股池规模：E={plan.eligible_count}，W={len(plan.base_pool)}，替补={len(plan.reserve_pool)}，新闻候选C={len(plan.event_candidates)}，W+C={len(plan.daily_research_universe)}",
        f"- 市场状态：{plan.market_regime or '待补'}（前日：{plan.prev_market_regime or '—'}，过热限仓：{plan.overheat_cap_tag}）",
        f"- 连续仓位预算：{plan.effective_budget:.1%}（原始：{plan.raw_budget:.1%}）；单股上限：{plan.stock_cap:.0%}；最多持仓：{plan.max_names} 只；方案 B 日频护栏：日常最多新进 {plan.daily_max_new_entries} 只、普通换股分差 ≥ {plan.daily_min_score_margin:.2f}；行业限额：{'已启用' if plan.industry_limits_applied else '未启用（平台无个股申万行业映射）'}",
        f"- 新闻覆盖：短窗口可见 {news_cov.get('visible_documents', 0)} 篇，匹配 {news_cov.get('matching_documents', 0)} 篇，LLM回执 {news_cov.get('llm_acknowledged_documents', 0)} 篇（接力跳过 {news_cov.get('carried_over_skipped_documents', 0)} 篇），规则扫描 {news_cov.get('rule_scanned_documents', 0)} 篇，正文降级日 {len(news_cov.get('body_degraded_dates') or [])} 天；长窗口风险扫描 {news_cov.get('long_risk_scanned_days', 0)} 天命中 {news_cov.get('long_risk_candidate_hits', 0)} 条（补拉正文 {len(news_cov.get('long_risk_body_days') or [])} 天）",
        f"- 合并风控触发：仓位受限/止损 {len(risk_caps)} 只，禁止新增/冷却 {len(no_inc)} 只，新闻极端退出 {len(news_exits)} 只，新闻观察 {len(news_watches)} 只；20日ADV覆盖 {len(adv_map)} 只。",
        f"- 分类行情截至 {plan.style_price_date}；两分位均≤{plan.defensive_threshold:.0%}为相对防御型，任一≥{plan.high_risk_threshold:.0%}为高风险型。",
        "- 当前阶段说明：第一部分夜间研究、第二部分开盘前方案 B 初始化与第三部分 09:35 盘中执行均已全链路接通（成交后盘中默认静默 HOLD，仅在必退风险股开板或拒单冷却重试时触发）；若需人工覆写请在 08:30 前上传 parameters.json。",
        "",
    ]
    if plan.ranked_symbols:
        lines += [
            f"## 综合排名（前 20；综合分 = V11因子分 + {plan.news_weight:.2f} × 新闻分）",
            "",
            "|名次|代码|来源|因子分|新闻分|综合分|风险触发|",
            "|---:|---|---|---:|---:|---:|---|",
        ]
        cand_set = set(plan.event_candidates)
        for idx, sym in enumerate(plan.ranked_symbols[:20], 1):
            fs = plan.factor_scores.get(sym)
            ns = plan.news_scores.get(sym, 0.0)
            cs = plan.composite_scores.get(sym)
            src = "C" if sym in cand_set else "W"
            tags = []
            if sym in risk_caps:
                tags.append(f"cap={risk_caps[sym]:.0%}")
            if sym in no_inc:
                tags.append("NO_INCREASE")
            if sym in news_exits:
                tags.append("EXIT")
            lines.append(
                f"|{idx}|{sym}|{src}|{'—' if fs is None else f'{fs:.4f}'}|"
                f"{ns:+.3f}|{'—' if cs is None else f'{cs:.4f}'}|{','.join(tags)}|"
            )
        lines.append("")

    lines += [
        "## 股池分类明细",
        "",
        "|代码|名称|来源|类别|下跌敏感度|敏感度分位|年化波动率|波动率分位|缺项编号|",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in plan.stock_styles:
        name = row.name.replace("|", "／").replace("\n", " ")[:40]
        issues = ";".join(row.issues[:3]) + (f"；共{len(row.issues)}项，详见Plan" if len(row.issues) > 3 else "")

        def fmt(value):
            return "—" if value is None else f"{value:.4f}"

        lines.append(
            f"|{row.symbol}|{name}|{row.source_pool}|{row.style_label or '待补资料'}|"
            f"{fmt(row.downside_beta)}|{fmt(row.downside_beta_percentile)}|{fmt(row.volatility)}|"
            f"{fmt(row.volatility_percentile)}|{issues}|"
        )
    lines += ["", "## 取数与降级提示", *[f"- {issue}" for issue in plan.issues]]
    if plan.news_carryover_json and plan.news_carryover_json != "{}":
        lines += [
            "",
            "## 跨日新闻接力摘要（可选回传至次日 planning-input/message.md）",
            "",
            "```json",
            plan.news_carryover_json,
            "```",
        ]
    content = ("\n".join(lines) + "\n").encode("utf-8")
    note = "\n\n报告达到64KiB上限，已截断；完整逐股原因保留在Plan。\n".encode("utf-8")
    return content.decode("utf-8") if len(content) <= 65536 else (
        content[:65536 - len(note)].decode("utf-8", errors="ignore") + note.decode("utf-8")
    )


class Agent(ArenaAgent):
    def prepare_daily(self, context: StrategyContext) -> DailyPlan:
        # 最外层兜底：任何未预期异常也返回保守合法 Plan，避免当天无法初始化。
        try:
            plan = self._prepare_daily(context)
        except Exception as exc:
            plan = Plan(
                generated_at=context.run_time,
                trading_date=context.trading_date.isoformat(),
                data_cutoff=context.data_cutoff.isoformat(),
                issues=[f"PREPARE_DAILY_UNEXPECTED_ERROR:{type(exc).__name__}"],
            )
        path = Path(PLANNING_FEEDBACK_PATH)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(feedback_text(plan), encoding="utf-8")
        except OSError:
            plan.issues.append("PLANNING_FEEDBACK_WRITE_FAILED")
        return plan

    def _prepare_daily(self, context: StrategyContext) -> Plan:
        started_at = clock_time.monotonic()
        raw_planning_message = _read_optional_planning_message()
        planning_note = raw_planning_message[:300]
        extra_issues: list[str] = []
        panels: dict = {}
        # 0) CSMAR 三表按需单次加载器：供股池高质量豁免/ROE补齐 与 V11 基本面因子共用
        # 2026-12-01 学校全库实测（22438行合并A表）：DeclareDate 仅 0.1%~0.8% 非空；
        # 线上实盘中 context.data 本身按 data_cutoff 做物理快照截断，故将 data_cutoff 作为可信首次采集时间传入，
        # 既不回填季末/法定截止日，又避免线上 roe/cfoa 覆盖率归零（离线历史回测仍默认 first_observed_at=None）。
        def _load_fundamentals(members):
            try:
                fdf, _, f_data_issues = fetch_csmar_fundamentals(
                    context.data,
                    members,
                    context.data_cutoff,
                    first_observed_at=context.data_cutoff,
                )
                extra_issues.extend(f_data_issues[:20])
                return fdf
            except Exception as exc:
                extra_issues.append(f"CSMAR_FUNDAMENTALS_FALLBACK:{type(exc).__name__}")
                return None

        try:
            result = build_classified_pool(
                context.data,
                context.trading_date,
                context.data_cutoff,
                fundamentals_loader=_load_fundamentals,
                include_high=True,
                benchmark_history_days=90,
                panels_out=panels,
            )
        except PoolDataError as exc:
            return Plan(
                generated_at=context.run_time,
                trading_date=context.trading_date.isoformat(),
                data_cutoff=context.data_cutoff.isoformat(),
                planning_note=planning_note,
                issues=[str(exc)],
            )

        eligible = result["eligible"]
        current_date = panels["current_date"]
        sessions = panels["sessions"]
        fundamentals = panels.get("fundamentals")

        # 1) 市场状态与连续仓位预算（无状态历史回推，不依赖跨日内存）
        idx_closes = _benchmark_close_series(panels.get("benchmark"))
        market_state = resolve_market_state(idx_closes, current_date)
        if market_state["status"] != "READY":
            extra_issues.append("MARKET_REGIME_DATA_PENDING")

        # 2) 统一新闻研究（10日短窗口 + 45日长窗口重大风险轻扫描 + 动态时间预算 + 跨日接力 + 1~3日反馈）
        news_study = None
        try:
            news_study = run_course_news_study(
                client=context.data,
                llm=getattr(context, "llm", None),
                securities_df=panels.get("securities"),
                bars=panels.get("bars"),
                adjustments=panels.get("adjustments"),
                benchmark=panels.get("benchmark"),
                sessions=sessions,
                trading_date=context.trading_date,
                data_cutoff=context.data_cutoff,
                eligible=eligible,
                base_pool=result["base_pool"],
                started_monotonic=started_at,
                run_time=context.run_time,
                planning_message=raw_planning_message,
            )
            if news_study.get("event_candidates"):
                result = attach_event_candidates(result, news_study["event_candidates"])
        except Exception as exc:
            extra_issues.append(f"NEWS_PIPELINE_FALLBACK:{type(exc).__name__}")

        # 4) 先合并 W+C，再在 eligible 全域算 Plan E 多因子分位（含估值 ep_ttm 与日内反转）并叠加非对称新闻分排序
        research_universe = result["daily_research_universe"]
        recent_days = [d for d in sessions if d <= current_date][-POOL.history_days:]
        close_mat, high_mat, amt_mat = build_adjusted_panels(
            panels.get("bars"), panels.get("adjustments"), eligible, recent_days,
        )
        open_mat = build_adjusted_open_panel(
            panels.get("bars"), panels.get("adjustments"), eligible, recent_days,
        )
        prev_closes = _extract_raw_prev_closes(panels.get("bars"), eligible)
        flow_ratio, flow_stab = compute_moneyflow_factors(
            panels.get("flows"), amt_mat, eligible,
            flow_days=POOL.flow_days, flow_unit_scale=POOL.flow_unit_scale,
        )
        raw_factors = compute_raw_factors(
            close_mat, amt_mat, eligible,
            fundamentals=fundamentals, open_mat=open_mat, raw_closes=prev_closes,
            flow_ratio=flow_ratio, flow_stab=flow_stab,
            vol_days=STYLE.vol_days, annual_sessions=STYLE.annual_sessions,
        )
        factor_result = score_universe(
            raw_factors,
            eligible,
            research_universe,
            regime=market_state.get("regime"),
            industries=None,
            missing_policy="renormalize",
        )
        extra_issues.append("INDUSTRY_MAPPING_UNAVAILABLE_FALLBACK_GLOBAL_RANK")

        # 5) 个股技术风控（含 7 日止损冷却期）与 20 日日均成交额（元，供开盘前流动性冲击护栏使用）
        overheat_5d = float((market_state.get("exec_params") or {}).get("overheat", 0.15))
        stock_risk = compute_stock_risk_controls(
            close_mat, high_mat, eligible, overheat_5d=overheat_5d,
        )
        adv_20d = compute_adv_20d(amt_mat, eligible)

        return to_plan(
            result,
            market_state=market_state,
            factor_result=factor_result,
            news_study=news_study,
            stock_risk=stock_risk,
            adv_20d=adv_20d,
            prev_closes=prev_closes,
            generated_at=context.run_time,
            planning_note=planning_note,
            extra_issues=extra_issues,
        )

    def initialize_execution(self, context: ExecutionInitializationContext, plan: DailyPlan) -> ExecutionState:
        # 最外层兜底：任何未预期异常也返回 trading_enabled=False 的合法 State，确保 09:25 绝不初始化失败。
        try:
            return self._initialize_execution(context, plan)
        except Exception as exc:
            return State(
                initialized_at=getattr(context, "run_time", None),
                trading_date=context.trading_date.isoformat() if hasattr(context, "trading_date") else "",
                research_status=str(getattr(plan, "status", "RESEARCH_DATA_PENDING")),
                portfolio_ready=bool(getattr(plan, "portfolio_ready", False)),
                news_integrated=bool(getattr(plan, "news_integrated", False)),
                is_weekly_rebalance_day=bool(getattr(plan, "is_weekly_rebalance_day", False)),
                market_regime=getattr(plan, "market_regime", None),
                trading_enabled=False,
                rebalance_mode="HOLD_ONLY",
                mode_reasons=["INIT_EXECUTION_UNEXPECTED_ERROR"],
                init_issues=[f"INIT_EXECUTION_UNEXPECTED_ERROR:{type(exc).__name__}"],
            )

    def _initialize_execution(self, context: ExecutionInitializationContext, plan: DailyPlan) -> State:
        eligible = get_eligible(plan) if hasattr(plan, "eligible_csv") else []
        styles_raw = _parse_plan_json(getattr(plan, "styles_by_symbol_json", "{}"), {})
        styles_map: dict[str, str | None] = {}
        for sym, meta in styles_raw.items():
            if isinstance(meta, dict):
                styles_map[str(sym)] = meta.get("style") if meta.get("data_status") == "READY" else None
            elif isinstance(meta, str) or meta is None:
                styles_map[str(sym)] = meta

        # 优先取全量 500 只综合分（方便兼容老仓查分），若缺失回退至 composite_scores
        scores_map: dict[str, float] = {}
        all_scores_raw = _parse_plan_json(getattr(plan, "all_scores_json", "{}"), {})
        for sym, val in all_scores_raw.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores_map[str(sym)] = float(val)
        for sym, val in (getattr(plan, "composite_scores", None) or {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores_map[str(sym)] = float(val)

        plan_risk_caps_raw = _parse_plan_json(getattr(plan, "risk_caps_json", "{}"), {})
        plan_risk_caps = {
            str(sym): float(val)
            for sym, val in plan_risk_caps_raw.items()
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        }
        plan_no_increase = [
            str(s) for s in _parse_plan_json(getattr(plan, "no_increase_json", "[]"), [])
            if isinstance(s, str)
        ]
        plan_news_exits = [
            str(s) for s in _parse_plan_json(getattr(plan, "news_exit_json", "[]"), [])
            if isinstance(s, str)
        ]
        adv_20d_raw = _parse_plan_json(getattr(plan, "adv_20d_json", "{}"), {})
        adv_20d_map = {
            str(sym): float(val)
            for sym, val in adv_20d_raw.items()
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        }
        news_scores_map: dict[str, float] = {}
        all_news_raw = _parse_plan_json(getattr(plan, "all_news_scores_json", "{}"), {})
        for sym, val in all_news_raw.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                news_scores_map[str(sym)] = float(val)
        for sym, val in (getattr(plan, "news_scores", None) or {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                news_scores_map[str(sym)] = float(val)

        raw_params = _read_optional_init_parameters()
        premarket = build_premarket_plan(
            account=context.account,
            rebalance_policy=context.rebalance_policy,
            plan_portfolio_ready=bool(getattr(plan, "portfolio_ready", False)),
            plan_news_integrated=bool(getattr(plan, "news_integrated", False)),
            plan_news_status=str(getattr(plan, "news_status", "NEWS_NOT_RUN")),
            is_weekly_rebalance_day=bool(getattr(plan, "is_weekly_rebalance_day", False)),
            market_regime=getattr(plan, "market_regime", None),
            plan_effective_budget=float(getattr(plan, "effective_budget", 0.0)),
            plan_tightened=bool(getattr(plan, "regime_tightened", False)),
            eligible=eligible,
            research_universe=tuple(getattr(plan, "daily_research_universe", ())),
            scores=scores_map,
            styles=styles_map,
            plan_category_caps=dict(getattr(plan, "category_caps", None) or {}),
            plan_risk_caps=plan_risk_caps,
            plan_no_increase=plan_no_increase,
            plan_news_exits=plan_news_exits,
            news_scores=news_scores_map,
            max_names=int(getattr(plan, "max_names", MAX_NAMES)),
            keep_rank=int(getattr(plan, "keep_rank", KEEP_RANK)),
            stock_cap=float(getattr(plan, "stock_cap", STOCK_CAP)),
            drift_band=float(getattr(plan, "drift_band", DRIFT_BAND)),
            daily_max_new_entries=int(getattr(plan, "daily_max_new_entries", DAILY_MAX_NEW_ENTRIES)),
            daily_min_score_margin=float(getattr(plan, "daily_min_score_margin", DAILY_MIN_SCORE_MARGIN)),
            raw_parameters_json=raw_params,
            require_category=True,
            adv_20d=adv_20d_map,
        )

        decision_interval = int(getattr(getattr(context, "schedule", None), "decision_interval_minutes", 5))
        return State(
            initialized_at=context.run_time,
            trading_date=context.trading_date.isoformat(),
            research_status=str(getattr(plan, "status", "RESEARCH_DATA_PENDING")),
            portfolio_ready=bool(getattr(plan, "portfolio_ready", False)),
            news_integrated=bool(getattr(plan, "news_integrated", False)),
            is_weekly_rebalance_day=bool(getattr(plan, "is_weekly_rebalance_day", False)),
            market_regime=getattr(plan, "market_regime", None),
            trading_enabled=bool(premarket["trading_enabled"]),
            rebalance_mode=str(premarket["rebalance_mode"]),
            mode_reasons=list(premarket["mode_reasons"]),
            has_actionable_delta=bool(premarket["has_actionable_delta"]),
            effective_budget=float(premarket["effective_budget"]),
            dd_cap=float(premarket["dd_cap"]),
            effective_tightened=bool(premarket["effective_tightened"]),
            turn_fraction=float(premarket["turn_fraction"]),
            daily_max_new_entries=int(premarket["daily_max_new_entries"]),
            daily_min_score_margin=float(premarket["daily_min_score_margin"]),
            approved_new_entries=list(premarket["approved_new_entries"]),
            category_caps=dict(premarket["category_caps"]),
            require_category=bool(premarket["require_category"]),
            max_names=int(premarket["max_names"]),
            keep_rank=int(premarket["keep_rank"]),
            stock_cap=float(premarket["stock_cap"]),
            drift_band=float(premarket["drift_band"]),
            max_rebalances_today=int(premarket["max_rebalances_today"]),
            remaining_rebalances_at_init=int(premarket["remaining_rebalances_at_init"]),
            min_interval_minutes=int(premarket["min_interval_minutes"]),
            decision_interval_minutes=decision_interval,
            applied_overrides=list(premarket["applied_overrides"]),
            ignored_overrides=list(premarket["ignored_overrides"]),
            init_issues=list(premarket["init_issues"]),
            opening_equity=float(premarket["opening_equity"]),
            opening_nav=float(premarket["opening_nav"]),
            opening_cash=float(premarket["opening_cash"]),
            opening_cash_weight=float(premarket["opening_cash_weight"]),
            opening_positions=dict(premarket["opening_positions"]),
            locked_weights=dict(premarket["locked_weights"]),
            out_of_universe_positions=list(premarket["out_of_universe_positions"]),
            missing_style_positions=list(premarket["missing_style_positions"]),
            pending_exit_symbols=list(premarket["pending_exit_symbols"]),
            draft_target_weights=dict(premarket["draft_target_weights"]),
            draft_reasons=dict(premarket["draft_reasons"]),
            effective_risk_caps_json=_compact_json(premarket["effective_risk_caps"]),
            effective_no_increase_json=_compact_json(premarket["effective_no_increase"]),
            effective_exits_json=_compact_json(premarket["effective_exits"]),
        )

    def on_market_update(
        self,
        update: MarketUpdateBatch,
        context: ExecutionContext,
        plan: DailyPlan,
        state: ExecutionState,
    ) -> ExecutionResult:
        state.observations += 1
        if state.first_decision_at is None:
            state.first_decision_at = context.decision_time
        try:
            return self._on_market_update(update, context, plan, state)
        except Exception as exc:
            state.last_intraday_note = f"ON_MARKET_UPDATE_ERROR:{type(exc).__name__}"
            return ExecutionResult.hold(state=state)

    def _on_market_update(
        self,
        update: MarketUpdateBatch,
        context: ExecutionContext,
        plan: DailyPlan,
        state: ExecutionState,
    ) -> ExecutionResult:
        eligible = get_eligible(plan) if hasattr(plan, "eligible_csv") else []
        prev_closes_raw = _parse_plan_json(getattr(plan, "prev_closes_json", "{}"), {})
        prev_closes = {
            str(sym): float(val)
            for sym, val in prev_closes_raw.items()
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        }
        risk_caps_raw = _parse_plan_json(getattr(state, "effective_risk_caps_json", "{}"), {})
        risk_caps = {
            str(sym): float(val)
            for sym, val in risk_caps_raw.items()
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        }
        no_increase = [
            str(s) for s in _parse_plan_json(getattr(state, "effective_no_increase_json", "[]"), [])
            if isinstance(s, str)
        ]
        exits = [
            str(s) for s in _parse_plan_json(getattr(state, "effective_exits_json", "[]"), [])
            if isinstance(s, str)
        ]

        decision = evaluate_intraday_decision(
            update=update,
            decision_time=context.decision_time,
            account=context.account,
            rebalance_policy=context.rebalance_policy,
            execution_feedback=context.execution_feedback,
            trading_enabled=bool(state.trading_enabled),
            rebalance_mode=str(state.rebalance_mode),
            effective_budget=float(state.effective_budget),
            opening_equity=float(state.opening_equity),
            draft_target_weights=dict(state.draft_target_weights or {}),
            effective_risk_caps=risk_caps,
            effective_no_increase=no_increase,
            effective_exits=exits,
            eligible_symbols=eligible,
            prev_closes=prev_closes,
            day_rebalance_done=bool(state.day_rebalance_done),
            rebalance_submitted_count=int(state.rebalance_submitted_count),
            rebalance_executed_count=int(state.rebalance_executed_count),
            rebalance_rejected_count=int(state.rebalance_rejected_count),
            last_executed_weights=dict(state.last_executed_weights or {}),
            last_feedback_status=state.last_feedback_status,
            last_rejection_code=state.last_rejection_code,
            last_feedback_request_id=str(state.last_feedback_request_id or ""),
            last_submit_kind=str(state.last_submit_kind or ""),
            cooldown_rounds=int(state.cooldown_rounds),
            extra_cash_buffer=float(state.extra_cash_buffer),
            in_flight=bool(state.pending_request_in_flight),
            day_halted=bool(state.day_halted),
        )

        # 回写 State 追踪状态（last_closes 仅保留相关活跃标的，严格控制在 250 项以内防超 SDK 256 上限）
        state.gaps_seen += int(decision["gaps_count"])
        state.suspensions_seen += int(decision["suspensions_count"])
        state.day_rebalance_done = bool(decision["day_rebalance_done"])
        state.rebalance_submitted_count = int(decision["rebalance_submitted_count"])
        state.rebalance_executed_count = int(decision["rebalance_executed_count"])
        state.rebalance_rejected_count = int(decision["rebalance_rejected_count"])
        state.last_executed_weights = dict(decision["last_executed_weights"])
        state.last_feedback_status = decision["last_feedback_status"]
        state.last_rejection_code = decision["last_rejection_code"]
        state.last_feedback_request_id = str(decision["last_feedback_request_id"])
        state.last_submit_kind = str(decision["submit_kind"])
        state.cooldown_rounds = int(decision["cooldown_rounds"])
        state.extra_cash_buffer = float(decision["extra_cash_buffer"])
        state.pending_request_in_flight = bool(decision["in_flight"])
        state.day_halted = bool(decision["day_halted"])
        state.last_intraday_note = str(decision["note"])[:200]

        latest_closes = decision["latest_closes"] or {}
        if latest_closes:
            active_syms = (
                set(context.account.positions.keys())
                | set(state.draft_target_weights.keys())
                | set(decision["target_weights"].keys())
            )
            merged_closes = dict(state.last_closes or {})
            for sym in sorted(active_syms):
                if sym in latest_closes:
                    merged_closes[sym] = round(float(latest_closes[sym]), 4)
            if len(merged_closes) > 250:
                keep_keys = sorted(active_syms)[:250]
                merged_closes = {k: merged_closes[k] for k in keep_keys if k in merged_closes}
            state.last_closes = merged_closes

        if decision["action"] == "REBALANCE":
            target_weights = dict(decision["target_weights"])
            state.last_submitted_weights = target_weights
            return ExecutionResult.rebalance_to(target_weights=target_weights, state=state)
        return ExecutionResult.hold(state=state)
