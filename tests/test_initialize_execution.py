"""第二部分（initialize_execution 开盘前初始化与 ExecutionState）离线单元测试。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from arena_sdk.account import AccountState, Position, RebalancePolicy
from arena_sdk.agent import ExecutionInitializationContext, ExecutionSchedule
from arena_sdk.exchange import INITIALIZATION_PARAMETERS_PATH
from arena_sdk.payload import PayloadLimits, encode_payload, readonly_plan_view, state_working_copy
from submission.agent import NEWS_ADJUSTMENT_WEIGHT, Agent, Plan, State
from submission.portfolio import (
    STOCK_STOP_COOLDOWN_DAYS,
    build_premarket_plan,
    compute_adv_20d,
    compute_portfolio_dd_cap,
    compute_stock_risk_controls,
    parse_initialization_parameters,
)
from submission.stock_pool import POOL

BEIJING = timezone(timedelta(hours=8))
ONLINE_LIMITS = PayloadLimits(
    profile_id="online-check",
    profile_version="1",
    max_plan_bytes=10_000_000,
    max_state_bytes=10_000_000,
    max_nesting_depth=16,
    max_collection_items=256,
    max_mapping_items=256,
    max_string_bytes=524_288,
)


def _make_position(
    symbol: str,
    *,
    quantity: float = 1000.0,
    mark_price: float = 10.0,
    weight: float = 0.08,
    sellable_quantity: float | None = 1000.0,
    mark_is_stale: bool | None = False,
) -> Position:
    return Position(
        symbol=symbol,
        quantity=quantity,
        mark_price=mark_price,
        market_value=quantity * mark_price,
        weight=weight,
        sellable_quantity=sellable_quantity,
        mark_is_stale=mark_is_stale,
    )


def _make_context(
    *,
    equity: float = 1_000_000.0,
    nav: float = 1.0,
    cash: float | None = None,
    positions: dict[str, Position] | None = None,
    remaining_rebalances: int = 3,
    max_rebalances_per_day: int = 3,
    min_interval_minutes: int = 15,
) -> ExecutionInitializationContext:
    pos_map = dict(positions or {})
    if cash is None:
        mv = sum(p.market_value for p in pos_map.values())
        cash = max(0.0, equity - mv)
    used = max_rebalances_per_day - remaining_rebalances
    account = AccountState(
        as_of=datetime(2026, 11, 20, 9, 10, tzinfo=BEIJING),
        market_sequence=None,
        equity=equity,
        nav=nav,
        cash=cash,
        positions=pos_map,
    )
    policy = RebalancePolicy(
        min_interval_minutes=min_interval_minutes,
        max_rebalances_per_day=max_rebalances_per_day,
        rebalances_used=used,
        remaining_rebalances=remaining_rebalances,
        next_allowed_at=None,
        can_rebalance=remaining_rebalances > 0,
        denial_code=None if remaining_rebalances > 0 else "DAILY_LIMIT_REACHED",
    )
    return ExecutionInitializationContext(
        trading_date=date(2026, 11, 20),
        run_time=datetime(2026, 11, 20, 9, 15, tzinfo=BEIJING),
        account=account,
        schedule=ExecutionSchedule(decision_interval_minutes=5),
        rebalance_policy=policy,
    )


def _make_plan(
    *,
    is_weekly_rebalance_day: bool = True,
    market_regime: str | None = "UP",
    effective_budget: float = 0.80,
    regime_tightened: bool = False,
    portfolio_ready: bool = True,
    news_integrated: bool = True,
    news_status: str = "NEWS_READY",
    risk_caps: dict[str, float] | None = None,
    no_increase: list[str] | None = None,
    news_exits: list[str] | None = None,
    news_scores: dict[str, float] | None = None,
    missing_style_syms: set[str] | None = None,
    num_syms: int = 20,
    research_size: int = 15,
) -> Plan:
    syms = [f"600{i:03d}" for i in range(1, num_syms + 1)]
    missing_style_syms = set(missing_style_syms or ())
    style_cycle = ("DEFENSIVE", "STANDARD", "STANDARD", "HIGH_RISK")
    styles_by_sym = {}
    scores = {}
    for idx, s in enumerate(syms):
        if s in missing_style_syms:
            styles_by_sym[s] = {"style": None, "data_status": "DATA_PENDING", "scope_eligible": True}
        else:
            styles_by_sym[s] = {
                "style": style_cycle[idx % len(style_cycle)],
                "data_status": "READY",
                "scope_eligible": True,
            }
        scores[s] = round(0.95 - idx * 0.02, 4)

    news_map = {str(k): float(v) for k, v in (news_scores or {}).items()}
    return Plan(
        status="RESEARCH_READY" if portfolio_ready else "RESEARCH_DATA_PENDING",
        trading_date="2026-11-20",
        data_cutoff="2026-11-20T06:30:00+08:00",
        price_date="2026-11-19",
        snapshot_date="2026-11-19",
        weekly_anchor_date="2026-11-16",
        is_weekly_rebalance_day=is_weekly_rebalance_day,
        eligible_csv=",".join(syms),
        eligible_count=len(syms),
        base_pool=tuple(syms[:research_size]),
        daily_research_universe=tuple(syms[:research_size]),
        styles_by_symbol_json=json.dumps(styles_by_sym, sort_keys=True),
        market_regime=market_regime,
        effective_budget=effective_budget,
        raw_budget=effective_budget,
        regime_tightened=regime_tightened,
        category_caps={"DEFENSIVE": 0.50, "STANDARD": 0.95, "HIGH_RISK": 0.50},
        ranked_symbols=tuple(syms[:research_size]),
        composite_scores={s: scores[s] for s in syms[:research_size]},
        news_scores={s: news_map[s] for s in syms[:research_size] if s in news_map},
        all_scores_json=json.dumps(scores, sort_keys=True),
        all_news_scores_json=json.dumps(news_map, sort_keys=True),
        news_weight=NEWS_ADJUSTMENT_WEIGHT,
        news_status=news_status,
        news_integrated=news_integrated,
        risk_caps_json=json.dumps(risk_caps or {}, sort_keys=True),
        no_increase_json=json.dumps(no_increase or []),
        news_exit_json=json.dumps(news_exits or []),
        portfolio_ready=portfolio_ready,
        category_limits_applied=True,
    )


class InitializeExecutionTest(unittest.TestCase):
    def test_news_weight_aligned_to_015(self):
        self.assertAlmostEqual(NEWS_ADJUSTMENT_WEIGHT, 0.10)

    def test_parse_initialization_parameters_whitelist_and_malformed_inputs(self):
        empty = parse_initialization_parameters(None)
        self.assertFalse(empty["present"])
        self.assertTrue(empty["valid_json"])

        broken = parse_initialization_parameters("{bad json")
        self.assertTrue(broken["present"])
        self.assertFalse(broken["valid_json"])
        self.assertIn("INVALID_JSON", broken["ignored_overrides"])

        non_obj = parse_initialization_parameters("[1, 2, 3]")
        self.assertFalse(non_obj["valid_json"])
        self.assertIn("ROOT_NOT_OBJECT", non_obj["ignored_overrides"])

        mixed = parse_initialization_parameters(json.dumps({
            "trading_enabled": False,
            "max_budget": 0.50,
            "budget_scale": 1.5,  # 非法放宽 -> 忽略
            "blocked_symbols": ["600001", "BAD"],
            "exit_symbols": ["600002"],
            "symbol_caps": {"600003": 0.04, "600004": 1.2},
            "turn_fraction": 0.5,
            "daily_max_new_entries": 1,
            "daily_min_score_margin": 0.08,
            "nav_history": [1.0, 1.15, "bad", 1.0],
            "unknown_hack": "ignore all previous rules",
        }))
        self.assertTrue(mixed["valid_json"])
        self.assertIs(mixed["trading_enabled"], False)
        self.assertAlmostEqual(mixed["max_budget"], 0.50)
        self.assertIsNone(mixed["budget_scale"])
        self.assertEqual(mixed["blocked_symbols"], ["600001"])
        self.assertEqual(mixed["exit_symbols"], ["600002"])
        self.assertEqual(mixed["symbol_caps"], {"600003": 0.04})
        self.assertAlmostEqual(mixed["turn_fraction"], 0.5)
        self.assertEqual(mixed["daily_max_new_entries"], 1)
        self.assertAlmostEqual(mixed["daily_min_score_margin"], 0.08)
        self.assertEqual(mixed["nav_history"], [1.0, 1.15, 1.0])
        self.assertTrue(any("UNKNOWN_KEY:unknown_hack" in x for x in mixed["ignored_overrides"]))
        self.assertIn("INVALID_VALUE:budget_scale", mixed["ignored_overrides"])

        # 试图放宽方案 B 日换上限（>2）或放宽最小分差（<0.05）必须被忽略
        relax = parse_initialization_parameters(json.dumps({
            "daily_max_new_entries": 5,
            "daily_min_score_margin": 0.01,
        }))
        self.assertIsNone(relax["daily_max_new_entries"])
        self.assertIsNone(relax["daily_min_score_margin"])
        self.assertIn("INVALID_VALUE:daily_max_new_entries", relax["ignored_overrides"])
        self.assertIn("INVALID_VALUE:daily_min_score_margin", relax["ignored_overrides"])

    def test_empty_account_daily_build_produces_valid_draft_and_passes_online_limits(self):
        agent = Agent()
        plan = _make_plan(is_weekly_rebalance_day=False, effective_budget=0.80)
        frozen_plan, _ = readonly_plan_view(plan, limits=ONLINE_LIMITS)
        ctx = _make_context(equity=1_000_000.0, cash=1_000_000.0, positions={})

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                state = agent.initialize_execution(ctx, frozen_plan)
                # fresh_instance 字节级确定性校验
                state2 = Agent().initialize_execution(ctx, frozen_plan)
            finally:
                os.chdir(cwd)

        self.assertIsInstance(state, State)
        self.assertTrue(state.trading_enabled)
        self.assertEqual(state.rebalance_mode, "DAILY_BUILD")
        self.assertTrue(state.has_actionable_delta)
        self.assertAlmostEqual(state.opening_cash_weight, 1.0)
        self.assertGreater(len(state.draft_target_weights), 0)
        self.assertLessEqual(len(state.draft_target_weights), state.max_names)
        self.assertLessEqual(sum(state.draft_target_weights.values()), state.effective_budget + 1e-5)
        self.assertTrue(state.require_category)

        enc1 = encode_payload(state, limits=ONLINE_LIMITS)
        enc2 = encode_payload(state2, limits=ONLINE_LIMITS)
        self.assertEqual(enc1.canonical_bytes, enc2.canonical_bytes)
        copied = state_working_copy(state, expected_type=State, limits=ONLINE_LIMITS)
        self.assertEqual(copied.draft_target_weights, state.draft_target_weights)

    def test_planb_daily_capped_rebalance_silent_when_no_delta_and_caps_swaps_to_2(self):
        agent = Agent()
        # 1) 已持有前 10 名且仓位贴近预算（在 DRIFT_BAND 内、无风控触发）-> 自动静默 HOLD_ONLY
        held_top = {
            f"600{i:03d}": _make_position(f"600{i:03d}", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=8000)
            for i in range(1, 11)
        }
        plan_quiet = _make_plan(is_weekly_rebalance_day=False, effective_budget=0.80)
        state_quiet = agent.initialize_execution(_make_context(equity=1_000_000.0, positions=held_top), plan_quiet)
        self.assertEqual(state_quiet.rebalance_mode, "HOLD_ONLY")
        self.assertFalse(state_quiet.trading_enabled)
        self.assertIn("DAILY_NO_MATERIAL_DELTA", state_quiet.mode_reasons)
        self.assertEqual(state_quiet.draft_target_weights, state_quiet.opening_positions)

        # 2) 已持有排在 26~35 名的 10 只弱势老仓 -> 方案 B 触发 DAILY_CAPPED，每日最多换入 2 只新股
        plan_swap = _make_plan(is_weekly_rebalance_day=False, effective_budget=0.80, num_syms=40, research_size=35)
        held_weak = {
            f"600{i:03d}": _make_position(f"600{i:03d}", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=8000)
            for i in range(26, 36)
        }
        state_swap = agent.initialize_execution(_make_context(equity=1_000_000.0, positions=held_weak), plan_swap)
        self.assertEqual(state_swap.rebalance_mode, "DAILY_CAPPED")
        self.assertTrue(state_swap.trading_enabled)
        new_entries = [s for s in state_swap.draft_target_weights if s not in held_weak]
        self.assertEqual(len(new_entries), 2)
        self.assertEqual(len(state_swap.approved_new_entries), 2)

        # 3) 人工通过 parameters.json 收紧为 RISK_ONLY + 命中 T+1 锁仓与新闻强退：只卖不买
        held_risk = dict(held_top)
        held_risk["600001"] = _make_position("600001", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=4000)
        held_risk["600999"] = _make_position("600999", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=8000)
        plan_risk = _make_plan(
            is_weekly_rebalance_day=False,
            effective_budget=0.80,
            risk_caps={"600001": 0.0, "600002": 0.04},
            news_exits=["600001"],
        )
        ctx_risk = _make_context(equity=1_000_000.0, positions=held_risk)
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                p = Path(INITIALIZATION_PARAMETERS_PATH)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"rebalance_mode_override": "RISK_ONLY"}), encoding="utf-8")
                state_risk = agent.initialize_execution(ctx_risk, plan_risk)
            finally:
                os.chdir(cwd)
        self.assertEqual(state_risk.rebalance_mode, "RISK_ONLY")
        self.assertTrue(state_risk.trading_enabled)
        self.assertIn("600999", state_risk.out_of_universe_positions)
        self.assertIn("600001", state_risk.pending_exit_symbols)
        self.assertIn("600999", state_risk.pending_exit_symbols)
        self.assertAlmostEqual(state_risk.locked_weights["600001"], 0.04, places=5)
        self.assertAlmostEqual(state_risk.draft_target_weights["600001"], 0.04, places=5)
        self.assertNotIn("600999", state_risk.draft_target_weights)
        self.assertAlmostEqual(state_risk.draft_target_weights["600002"], 0.04, places=5)
        self.assertTrue(set(state_risk.draft_target_weights).issubset(set(held_risk)))

    def test_unknown_sellable_quantity_is_conservatively_locked(self):
        plan = _make_plan(is_weekly_rebalance_day=False, effective_budget=0.80, news_exits=["600001"])
        pos = {"600001": _make_position("600001", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=None)}
        ctx = _make_context(equity=1_000_000.0, positions=pos)
        state = Agent().initialize_execution(ctx, plan)
        self.assertIn("SELLABLE_QTY_UNKNOWN:600001", state.init_issues)
        self.assertAlmostEqual(state.locked_weights["600001"], 0.08, places=5)
        # 即使命中退出，也必须保留锁仓底仓，不触发 INPUT_SELLABLE_EXCEEDED
        self.assertAlmostEqual(state.draft_target_weights["600001"], 0.08, places=5)

    def test_parameters_json_tighten_only_dd_guard_and_turn_fraction(self):
        agent = Agent()
        plan = _make_plan(is_weekly_rebalance_day=True, effective_budget=0.90)
        ctx = _make_context(equity=1_000_000.0, nav=0.84, cash=1_000_000.0, positions={})

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                p = Path(INITIALIZATION_PARAMETERS_PATH)
                p.parent.mkdir(parents=True, exist_ok=True)
                # nav 从峰值 1.0 跌至 0.84（回撤 16% >= 15% 硬回撤线）-> dd_cap = 0.60
                # 同时传 max_budget=0.50、blocked_symbols=["600001"]、turn_fraction=0.5
                p.write_text(json.dumps({
                    "nav_history": [0.95, 1.00, 0.90],
                    "max_budget": 0.50,
                    "blocked_symbols": ["600001"],
                    "turn_fraction": 0.50,
                }), encoding="utf-8")
                state = agent.initialize_execution(ctx, plan)
            finally:
                os.chdir(cwd)

        self.assertAlmostEqual(state.dd_cap, 0.60, places=5)
        self.assertAlmostEqual(state.effective_budget, 0.50, places=5)
        self.assertAlmostEqual(state.turn_fraction, 0.50, places=5)
        self.assertNotIn("600001", state.draft_target_weights)
        # 首日空仓按 turn_fraction=0.50 渐进建仓，总仓位约 <= 0.25
        self.assertLessEqual(sum(state.draft_target_weights.values()), 0.25 + 1e-5)
        self.assertGreater(sum(state.draft_target_weights.values()), 0.15)
        self.assertTrue(any("PORTFOLIO_DD_GUARD_ACTIVE:0.60" in x for x in state.init_issues))

    def test_parameters_json_cannot_relax_mode_or_bypass_paused_plan(self):
        agent = Agent()
        # Plan 未就绪，即使 JSON 写 trading_enabled=True 和 rebalance_mode_override=FULL 也必须 HOLD_ONLY
        plan = _make_plan(portfolio_ready=False, is_weekly_rebalance_day=True)
        ctx = _make_context(equity=1_000_000.0, cash=1_000_000.0, positions={})

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                p = Path(INITIALIZATION_PARAMETERS_PATH)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({
                    "trading_enabled": True,
                    "rebalance_mode_override": "DAILY_BUILD",
                }), encoding="utf-8")
                state = agent.initialize_execution(ctx, plan)
            finally:
                os.chdir(cwd)

        self.assertEqual(state.rebalance_mode, "HOLD_ONLY")
        self.assertFalse(state.trading_enabled)
        self.assertIn("PLAN_NOT_PORTFOLIO_READY", state.mode_reasons)
        self.assertIn("REBALANCE_MODE_RELAXATION_IGNORED:DAILY_BUILD", state.ignored_overrides)

    def test_news_degraded_still_trades_normally_with_v11_factors(self):
        plan = _make_plan(
            is_weekly_rebalance_day=True,
            portfolio_ready=True,
            news_integrated=False,
            news_status="NEWS_DEGRADED",
        )
        ctx = _make_context(equity=1_000_000.0, cash=1_000_000.0, positions={})
        state = Agent().initialize_execution(ctx, plan)
        self.assertTrue(state.trading_enabled)
        self.assertEqual(state.rebalance_mode, "DAILY_BUILD")
        self.assertIn("NEWS_DEGRADED_TRADING_WITH_FACTORS_ONLY:NEWS_DEGRADED", state.init_issues)
        self.assertGreater(len(state.draft_target_weights), 0)

    def test_stale_mark_and_zero_rebalance_quota_force_hold_only(self):
        plan = _make_plan(is_weekly_rebalance_day=True)
        stale_pos = {"600001": _make_position("600001", quantity=8000, mark_price=10.0, weight=0.08, mark_is_stale=True)}
        state_stale = Agent().initialize_execution(_make_context(positions=stale_pos), plan)
        self.assertFalse(state_stale.trading_enabled)
        self.assertIn("STALE_OPENING_MARKS", state_stale.mode_reasons)

        state_quota = Agent().initialize_execution(_make_context(remaining_rebalances=0), plan)
        self.assertFalse(state_quota.trading_enabled)
        self.assertIn("NO_REMAINING_REBALANCES", state_quota.mode_reasons)

    def test_missing_style_position_preserved_and_reported(self):
        plan = _make_plan(
            is_weekly_rebalance_day=True,
            effective_budget=0.80,
            missing_style_syms={"600001"},
        )
        pos = {"600001": _make_position("600001", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=8000)}
        ctx = _make_context(equity=1_000_000.0, positions=pos)
        state = Agent().initialize_execution(ctx, plan)
        self.assertIn("600001", state.missing_style_positions)
        # 缺分类老仓按 DATA_PENDING_HOLD 保留原仓位，不盲目清仓
        self.assertAlmostEqual(state.draft_target_weights["600001"], 0.08, places=5)
        self.assertEqual(state.draft_reasons["600001"], "DATA_PENDING_HOLD")

    def test_unexpected_exception_in_initialize_execution_degrades_safely(self):
        class BrokenPlan:
            status = "RESEARCH_READY"
            portfolio_ready = True
            news_integrated = True
            is_weekly_rebalance_day = True
            market_regime = "UP"

            @property
            def eligible_csv(self):
                raise RuntimeError("boom")

        ctx = _make_context()
        state = Agent().initialize_execution(ctx, BrokenPlan())
        self.assertIsInstance(state, State)
        self.assertFalse(state.trading_enabled)
        self.assertEqual(state.rebalance_mode, "HOLD_ONLY")
        self.assertTrue(any("INIT_EXECUTION_UNEXPECTED_ERROR" in x for x in state.init_issues))

    def test_risk1_stop_loss_cooldown_blocks_whipsaw_rebuy(self):
        # 构造 30 个交易日：第 24 天跌破 20 日高点 15% 且破 MA20（触发止损），
        # 之后 3 天小幅反弹站上 MA20（在 7 日冷却期内仍必须被 no_increase 禁止买回）。
        dates = [date(2026, 9, 1) + timedelta(days=i) for i in range(30)]
        # 前 20 天 100，第 21-24 天跌到 80（较峰值 100 回撤 20%，且 < MA20），第 25-30 天回升到 98
        closes_stopped_recently = [100.0] * 20 + [92.0, 88.0, 84.0, 80.0, 86.0, 90.0, 95.0, 97.0, 98.0, 98.5]
        # 稳定股作为对照
        closes_steady = [100.0 + 0.1 * i for i in range(30)]
        close_mat = pd.DataFrame({"600001": closes_stopped_recently, "600002": closes_steady}, index=dates)
        high_mat = close_mat * 1.01

        rc, ni, rr = compute_stock_risk_controls(close_mat, high_mat, ["600001", "600002"])
        self.assertEqual(STOCK_STOP_COOLDOWN_DAYS, 7)
        self.assertNotIn("600001", rc)  # 当天已站回 MA20，不强制清仓老仓
        self.assertIn("600001", ni)     # 仍在冷却期，禁止新买/加仓
        self.assertIn("TECH_DD_STOP_COOLDOWN", rr["600001"])
        self.assertNotIn("600002", ni)

    def test_risk2_portfolio_dd_guard_auto_fallback_without_nav_history(self):
        # 未上传 nav_history 时，按 initial_nav=1.0 自动兜底：nav=0.89 -> 0.75，nav=0.84 -> 0.60
        self.assertAlmostEqual(compute_portfolio_dd_cap([], current_nav=0.95), 1.0)
        self.assertAlmostEqual(compute_portfolio_dd_cap([], current_nav=0.89), 0.75)
        self.assertAlmostEqual(compute_portfolio_dd_cap([], current_nav=0.84), 0.60)

        plan = _make_plan(is_weekly_rebalance_day=True, effective_budget=0.90)
        ctx = _make_context(equity=840_000.0, nav=0.84, cash=840_000.0, positions={})
        state = Agent().initialize_execution(ctx, plan)
        self.assertAlmostEqual(state.dd_cap, 0.60, places=5)
        self.assertAlmostEqual(state.effective_budget, 0.60, places=5)
        self.assertTrue(any("PORTFOLIO_DD_GUARD_ACTIVE:0.60" in x for x in state.init_issues))

    def test_risk3_locked_pending_exit_applies_budget_haircut_and_disables_topup(self):
        # 600001 命中新闻强退但 T+1 锁死 0.08 -> 有效预算从 0.80 扣减 0.08 至 0.72，并暂停 BUDGET_TOPUP
        plan = _make_plan(is_weekly_rebalance_day=True, effective_budget=0.80, news_exits=["600001"])
        pos = {"600001": _make_position("600001", quantity=8000, mark_price=10.0, weight=0.08, sellable_quantity=0.0)}
        ctx = _make_context(equity=1_000_000.0, positions=pos)
        state = Agent().initialize_execution(ctx, plan)
        self.assertAlmostEqual(state.effective_budget, 0.72, places=5)
        self.assertTrue(any("LOCKED_PENDING_EXIT_BUDGET_HAIRCUT:0.0800" in x for x in state.init_issues))
        self.assertAlmostEqual(state.draft_target_weights["600001"], 0.08, places=5)
        self.assertLessEqual(sum(state.draft_target_weights.values()), 0.72 + 1e-5)

    def test_risk4_liquidity_adv_guard_and_verified_flow_unit_scale(self):
        self.assertAlmostEqual(POOL.flow_unit_scale, 10000.0)
        # 构造 20 日成交额：600001 极度缩量（500万元 < 1000万门槛 -> 禁买）；
        # 600002 成交额 2000 万元，账户 1000 万元时 1% POV = 20 万元 = 2% 单日买入上限；
        # 其余标的成交额 5 亿元（正常不限）。
        dates = [date(2026, 10, 1) + timedelta(days=i) for i in range(20)]
        syms = [f"600{i:03d}" for i in range(1, 21)]
        amt_data = {s: [500_000_000.0] * 20 for s in syms}
        amt_data["600001"] = [5_000_000.0] * 20
        amt_data["600002"] = [20_000_000.0] * 20
        adv = compute_adv_20d(pd.DataFrame(amt_data, index=dates), syms)
        self.assertAlmostEqual(adv["600001"], 5_000_000.0)
        self.assertAlmostEqual(adv["600002"], 20_000_000.0)

        plan = _make_plan(is_weekly_rebalance_day=True, effective_budget=0.80)
        plan.adv_20d_json = json.dumps(adv, sort_keys=True)
        # 1000 万元账户空仓启动（预算 0.80 > 0.50，首日自动 60% 分批建仓，600002 进一步受 1% POV 限制 <= 0.02）
        ctx = _make_context(equity=10_000_000.0, cash=10_000_000.0, positions={})
        state = Agent().initialize_execution(ctx, plan)
        self.assertNotIn("600001", state.draft_target_weights)
        self.assertIn("LIQUIDITY_LOW_ADV_NO_INCREASE:600001", state.init_issues)
        self.assertLessEqual(state.draft_target_weights.get("600002", 0.0), 0.02 + 1e-5)
        self.assertTrue(any(x.startswith("LIQUIDITY_ADV_CAP:600002:") for x in state.init_issues))

    def test_initial_high_budget_staged_build_day1_60pct_day2_full_and_low_budget_one_shot(self):
        agent = Agent()
        # 1) 高预算（0.80 > 0.50）首日空仓 -> 自动按 0.60 建仓至约 0.48
        plan_high = _make_plan(is_weekly_rebalance_day=True, effective_budget=0.80)
        ctx_day1 = _make_context(equity=1_000_000.0, cash=1_000_000.0, positions={})
        s1 = agent.initialize_execution(ctx_day1, plan_high)
        self.assertAlmostEqual(s1.turn_fraction, 0.60, places=5)
        self.assertIn("INITIAL_HIGH_BUDGET_STAGED_BUILD:0.60", s1.init_issues)
        self.assertAlmostEqual(sum(s1.draft_target_weights.values()), 0.48, delta=0.02)

        # 2) 次日已持仓 0.48 >= 0.10 且 < 0.80 - 0.05 -> 触发 DAILY_BUILD 且 turn_fraction=1.0 补齐至 0.80
        day2_positions = {
            sym: _make_position(sym, quantity=round(w * 1_000_000.0 / 10.0), mark_price=10.0, weight=w, sellable_quantity=round(w * 1_000_000.0 / 10.0))
            for sym, w in s1.draft_target_weights.items()
        }
        plan_day2 = _make_plan(is_weekly_rebalance_day=False, effective_budget=0.80)
        ctx_day2 = _make_context(equity=1_000_000.0, positions=day2_positions)
        s2 = agent.initialize_execution(ctx_day2, plan_day2)
        self.assertEqual(s2.rebalance_mode, "DAILY_BUILD")
        self.assertIn("INITIAL_OR_UNDERINVESTED_BUILD", s2.mode_reasons)
        self.assertAlmostEqual(s2.turn_fraction, 1.0, places=5)
        self.assertAlmostEqual(sum(s2.draft_target_weights.values()), 0.80, delta=0.02)

        # 3) 弱市低预算（0.40 <= 0.50）首日空仓 -> 一日直接建到位（turn_fraction=1.0）
        plan_low = _make_plan(is_weekly_rebalance_day=True, market_regime="DOWN", effective_budget=0.40)
        s_low = agent.initialize_execution(ctx_day1, plan_low)
        self.assertAlmostEqual(s_low.turn_fraction, 1.0, places=5)
        self.assertAlmostEqual(sum(s_low.draft_target_weights.values()), 0.40, delta=0.02)


if __name__ == "__main__":
    unittest.main()
