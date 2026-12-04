"""第三部分（on_market_update 盘中 5 分钟执行、09:35 主调仓、严苛风控与 V2 延迟反馈闭环）单元测试。"""
from __future__ import annotations

import json
import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from arena_sdk.account import AccountState, Position, RebalancePolicy
from arena_sdk.agent import ExecutionContext, ExecutionSchedule
from arena_sdk.execution import (
    ExecutionFeedback,
    ExecutionRejection,
    ExecutionStatus,
    TargetPortfolio,
)
from arena_sdk.market import (
    BarAbsenceReason,
    MarketDataQuality,
    MarketGapReason,
    MarketMinute,
    MarketUpdateBatch,
)
from arena_sdk.market_status import (
    InstrumentMarketStatus,
    MarketLimitState,
    MarketStatusReason,
)
from arena_sdk.payload import PayloadLimits, encode_payload, readonly_plan_view
from submission.agent import Agent, Plan, State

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


def _pos(
    sym: str,
    *,
    qty: float = 10000.0,
    price: float = 10.0,
    weight: float = 0.10,
    sellable: float | None = 10000.0,
    stale: bool | None = False,
) -> Position:
    return Position(
        symbol=sym,
        quantity=qty,
        mark_price=price,
        market_value=qty * price,
        weight=weight,
        sellable_quantity=sellable,
        mark_is_stale=stale,
    )


def _status(
    at: datetime,
    *,
    buy_allowed: bool | None = True,
    sell_allowed: bool | None = True,
    suspended: bool | None = False,
    limit_up: float | None = 11.0,
    limit_down: float | None = 9.0,
    limit_state: MarketLimitState = MarketLimitState.NORMAL,
    reason_code: MarketStatusReason = MarketStatusReason.NORMAL,
) -> InstrumentMarketStatus:
    return InstrumentMarketStatus(
        status_as_of=at,
        suspended=suspended,
        limit_state=limit_state,
        limit_up=limit_up,
        limit_down=limit_down,
        limits_applicable=True,
        buy_allowed=buy_allowed,
        sell_allowed=sell_allowed,
        reason_code=reason_code,
    )


def _batch(
    trading_date: date,
    hh: int,
    mm: int,
    seq: int,
    prices: dict[str, float],
    *,
    statuses_override: dict[str, InstrumentMarketStatus] | None = None,
    gap_syms: set[str] | None = None,
    suspended_syms: set[str] | None = None,
    pre_closes: dict[str, float] | None = None,
) -> MarketUpdateBatch:
    end_dt = datetime(trading_date.year, trading_date.month, trading_date.day, hh, mm, tzinfo=BEIJING)
    start_dt = end_dt - timedelta(minutes=5)
    bar_start = end_dt - timedelta(minutes=1)
    gap_syms = set(gap_syms or ())
    suspended_syms = set(suspended_syms or ())
    statuses_override = dict(statuses_override or {})

    rows = []
    statuses = {}
    data_gaps = {}
    bar_absences = {}

    for sym, px in sorted(prices.items()):
        if sym in gap_syms:
            data_gaps[(seq, sym)] = MarketGapReason.MISSING_BAR_AT_CUTOFF
            statuses[(seq, sym)] = statuses_override.get(
                sym,
                _status(
                    end_dt,
                    buy_allowed=None,
                    sell_allowed=None,
                    suspended=None,
                    limit_state=MarketLimitState.UNKNOWN,
                    reason_code=MarketStatusReason.MARKET_FACTS_UNAVAILABLE,
                ),
            )
            continue
        if sym in suspended_syms:
            bar_absences[(seq, sym)] = BarAbsenceReason.FULL_MINUTE_SUSPENSION
            statuses[(seq, sym)] = statuses_override.get(
                sym,
                _status(
                    end_dt,
                    buy_allowed=False,
                    sell_allowed=False,
                    suspended=True,
                    reason_code=MarketStatusReason.SUSPENDED,
                ),
            )
            continue
        rows.append({
            "sequence": seq,
            "symbol": sym,
            "bar_start": bar_start,
            "bar_end": end_dt,
            "open": px,
            "high": px,
            "low": px,
            "close": px,
            "volume": 100000.0,
            "amount": 100000.0 * px,
        })
        base_pre = (pre_closes or {}).get(sym, px)
        statuses[(seq, sym)] = statuses_override.get(
            sym,
            _status(end_dt, limit_up=round(base_pre * 1.10, 2), limit_down=round(base_pre * 0.90, 2)),
        )

    bars_df = pd.DataFrame(
        rows,
        columns=["sequence", "symbol", "bar_start", "bar_end", "open", "high", "low", "close", "volume", "amount"],
    )
    bars_df["sequence"] = bars_df["sequence"].astype("int64")
    bars_df["symbol"] = bars_df["symbol"].astype("string")
    for col in ("open", "high", "low", "close", "volume", "amount"):
        bars_df[col] = bars_df[col].astype("float64")
    quality = MarketDataQuality.PARTIAL if data_gaps else MarketDataQuality.COMPLETE
    return MarketUpdateBatch(
        trading_date=trading_date,
        first_sequence=seq,
        last_sequence=seq,
        start_time=bar_start,
        end_time=end_dt,
        quality=quality,
        warnings=(),
        bars=bars_df,
        minutes=(MarketMinute(sequence=seq, start_time=bar_start, end_time=end_dt),),
        instrument_statuses=MappingProxyType(statuses),
        bar_absences=MappingProxyType(bar_absences),
        data_gaps=MappingProxyType(data_gaps),
    )


def _exec_ctx(
    trading_date: date,
    hh: int,
    mm: int,
    *,
    equity: float = 1_000_000.0,
    positions: dict[str, Position] | None = None,
    remaining_rebalances: int = 48,
    can_rebalance: bool = True,
    feedback: ExecutionFeedback | None = None,
) -> ExecutionContext:
    dt = datetime(trading_date.year, trading_date.month, trading_date.day, hh, mm, tzinfo=BEIJING)
    pos_map = dict(positions or {})
    cash = max(0.0, equity - sum(p.market_value for p in pos_map.values()))
    account = AccountState(
        as_of=dt,
        market_sequence=1,
        equity=equity,
        nav=equity / 1_000_000.0,
        cash=cash,
        positions=pos_map,
    )
    policy = RebalancePolicy(
        min_interval_minutes=0,
        max_rebalances_per_day=48,
        rebalances_used=48 - remaining_rebalances,
        remaining_rebalances=remaining_rebalances,
        next_allowed_at=None,
        can_rebalance=can_rebalance,
        denial_code=None if can_rebalance else "DAILY_LIMIT_REACHED",
    )
    return ExecutionContext(
        trading_date=trading_date,
        decision_time=dt,
        account=account,
        schedule=ExecutionSchedule(decision_interval_minutes=5),
        rebalance_policy=policy,
        execution_feedback=feedback,
    )


def _plan_and_state(
    *,
    draft_targets: dict[str, float],
    effective_budget: float = 0.85,
    opening_equity: float = 1_000_000.0,
    prev_closes: dict[str, float] | None = None,
    risk_caps: dict[str, float] | None = None,
    no_increase: list[str] | None = None,
    exits: list[str] | None = None,
    rebalance_mode: str = "DAILY_CAPPED",
    trading_enabled: bool = True,
) -> tuple[Plan, State]:
    syms = sorted(set(draft_targets) | set(prev_closes or {}) | set(exits or {}) | {"600001", "600002", "600003", "600004"})
    plan = Plan(
        status="RESEARCH_READY",
        trading_date="2026-12-04",
        eligible_csv=",".join(syms),
        eligible_count=len(syms),
        base_pool=tuple(syms),
        daily_research_universe=tuple(syms),
        prev_closes_json=json.dumps(prev_closes or {s: 10.0 for s in syms}, sort_keys=True),
        portfolio_ready=True,
    )
    state = State(
        trading_date="2026-12-04",
        research_status="RESEARCH_READY",
        portfolio_ready=True,
        trading_enabled=trading_enabled,
        rebalance_mode=rebalance_mode,
        effective_budget=effective_budget,
        opening_equity=opening_equity,
        opening_nav=1.0,
        draft_target_weights=dict(draft_targets),
        effective_risk_caps_json=json.dumps(risk_caps or {}, sort_keys=True),
        effective_no_increase_json=json.dumps(no_increase or []),
        effective_exits_json=json.dumps(exits or []),
    )
    return plan, state


class IntradayExecutionTest(unittest.TestCase):
    def setUp(self):
        self.d = date(2026, 12, 4)
        self.agent = Agent()

    def test_0935_primary_rebalance_then_strict_hold_after_executed(self):
        plan, state = _plan_and_state(
            draft_targets={"600001": 0.50, "600002": 0.50},
            effective_budget=1.0,  # 验证 1% 现金缓冲将总权重压至 <= 0.99
        )
        frozen_plan, _ = readonly_plan_view(plan, limits=ONLINE_LIMITS)
        prices = {"600001": 10.0, "600002": 10.0}

        # 09:35 第一轮立即执行主调仓
        res1 = self.agent.on_market_update(
            _batch(self.d, 9, 35, 5, prices),
            _exec_ctx(self.d, 9, 35),
            frozen_plan,
            state,
        )
        self.assertEqual(res1.action, "REBALANCE")
        self.assertAlmostEqual(sum(res1.target_portfolio.weights.values()), 0.99, places=4)
        self.assertEqual(res1.state.rebalance_submitted_count, 1)
        self.assertTrue(res1.state.pending_request_in_flight)

        # 09:40 收到 EXECUTED 反馈 -> 锁定 day_rebalance_done=True，全天其余轮次严格 HOLD
        exec_dt = datetime(2026, 12, 4, 9, 37, tzinfo=BEIJING)
        fb = ExecutionFeedback(
            request_id="req-1",
            status=ExecutionStatus.EXECUTED,
            requested_portfolio=res1.target_portfolio,
            decision_time=datetime(2026, 12, 4, 9, 35, tzinfo=BEIJING),
            decision_market_sequence=5,
            scheduled_for=exec_dt,
            executed_at=exec_dt,
            execution_prices=MappingProxyType(prices),
            applied_portfolio=res1.target_portfolio,
            rejection=None,
        )
        live_pos = {
            "600001": _pos("600001", qty=49500, price=10.0, weight=0.495, sellable=0.0),
            "600002": _pos("600002", qty=49500, price=10.0, weight=0.495, sellable=0.0),
        }
        res2 = self.agent.on_market_update(
            _batch(self.d, 9, 40, 10, prices),
            _exec_ctx(self.d, 9, 40, positions=live_pos, feedback=fb),
            frozen_plan,
            res1.state,
        )
        self.assertEqual(res2.action, "HOLD")
        self.assertTrue(res2.state.day_rebalance_done)
        self.assertEqual(res2.state.rebalance_executed_count, 1)
        self.assertEqual(res2.state.last_intraday_note, "HOLD_DAY_REBALANCE_DONE")

        # 同一 request_id 再次透传不重复计数，且 14:00 仍严格 HOLD
        res3 = self.agent.on_market_update(
            _batch(self.d, 14, 0, 180, prices),
            _exec_ctx(self.d, 14, 0, positions=live_pos, feedback=fb),
            frozen_plan,
            res2.state,
        )
        self.assertEqual(res3.action, "HOLD")
        self.assertEqual(res3.state.rebalance_executed_count, 1)
        # 确认 State 可通过线上 256 项/字节限制编码
        enc = encode_payload(res3.state, limits=ONLINE_LIMITS)
        self.assertGreater(len(enc.canonical_bytes), 0)

    def test_midday_risk_exit_unlock_triggers_sell_only_after_primary_done(self):
        # 600003 为必退风险股，09:35 跌停不可卖，10:30 开板可卖 -> 触发一次 RISK_EXIT_ONLY 补卖
        plan, state = _plan_and_state(
            draft_targets={"600001": 0.10, "600002": 0.10},
            effective_budget=0.80,
            risk_caps={"600003": 0.0},
            exits=["600003"],
        )
        held = {
            "600001": _pos("600001", qty=10000, price=10.0, weight=0.10, sellable=10000),
            "600003": _pos("600003", qty=10000, price=9.0, weight=0.09, sellable=10000),
        }
        dt_935 = datetime(2026, 12, 4, 9, 35, tzinfo=BEIJING)
        limit_down_st = _status(dt_935, buy_allowed=True, sell_allowed=False, limit_state=MarketLimitState.DOWN, reason_code=MarketStatusReason.LIMIT_DOWN)
        res1 = self.agent.on_market_update(
            _batch(self.d, 9, 35, 5, {"600001": 10.0, "600002": 10.0, "600003": 9.0}, statuses_override={"600003": limit_down_st}),
            _exec_ctx(self.d, 9, 35, positions=held),
            plan,
            state,
        )
        self.assertEqual(res1.action, "REBALANCE")
        # 09:35 600003 跌停必须原权保留在完整目标里，同时正常买入 600002
        self.assertAlmostEqual(res1.target_portfolio.weights["600003"], 0.09, places=4)
        self.assertAlmostEqual(res1.target_portfolio.weights["600002"], 0.10, places=4)

        # 09:40 主调仓成交
        fb_ok = ExecutionFeedback(
            request_id="req-prim",
            status=ExecutionStatus.EXECUTED,
            requested_portfolio=res1.target_portfolio,
            decision_time=dt_935,
            decision_market_sequence=5,
            scheduled_for=dt_935 + timedelta(minutes=2),
            executed_at=dt_935 + timedelta(minutes=2),
            execution_prices=MappingProxyType({"600001": 10.0, "600002": 10.0, "600003": 9.0}),
            applied_portfolio=res1.target_portfolio,
            rejection=None,
        )
        held_after = {
            "600001": _pos("600001", qty=10000, price=10.0, weight=0.10, sellable=10000),
            "600002": _pos("600002", qty=10000, price=10.0, weight=0.10, sellable=0),
            "600003": _pos("600003", qty=10000, price=9.0, weight=0.09, sellable=10000),
        }
        # 09:40 仍跌停 -> HOLD
        dt_940 = datetime(2026, 12, 4, 9, 40, tzinfo=BEIJING)
        st_still_down = _status(dt_940, buy_allowed=True, sell_allowed=False, limit_state=MarketLimitState.DOWN, reason_code=MarketStatusReason.LIMIT_DOWN)
        res2 = self.agent.on_market_update(
            _batch(self.d, 9, 40, 10, {"600001": 10.0, "600002": 10.0, "600003": 9.0}, statuses_override={"600003": st_still_down}),
            _exec_ctx(self.d, 9, 40, positions=held_after, feedback=fb_ok),
            plan,
            res1.state,
        )
        self.assertEqual(res2.action, "HOLD")
        self.assertTrue(res2.state.day_rebalance_done)

        # 10:30 600003 打开跌停恢复可卖 -> 触发一次只卖不买 RISK_EXIT_ONLY，清掉 600003 且不加仓其他股
        res3 = self.agent.on_market_update(
            _batch(self.d, 10, 30, 60, {"600001": 10.0, "600002": 10.0, "600003": 9.2}),
            _exec_ctx(self.d, 10, 30, positions=held_after),
            plan,
            res2.state,
        )
        self.assertEqual(res3.action, "REBALANCE")
        self.assertNotIn("600003", res3.target_portfolio.weights)
        self.assertAlmostEqual(res3.target_portfolio.weights["600001"], 0.10, places=4)
        self.assertAlmostEqual(res3.target_portfolio.weights["600002"], 0.10, places=4)
        self.assertEqual(res3.state.last_submit_kind, "RISK_EXIT_ONLY")

    def test_held_data_gap_forces_safe_hold(self):
        plan, state = _plan_and_state(draft_targets={"600002": 0.10})
        held = {"600001": _pos("600001", qty=10000, price=10.0, weight=0.10, sellable=10000)}
        res = self.agent.on_market_update(
            _batch(self.d, 9, 35, 5, {"600001": 10.0, "600002": 10.0}, gap_syms={"600001"}),
            _exec_ctx(self.d, 9, 35, positions=held),
            plan,
            state,
        )
        self.assertEqual(res.action, "HOLD")
        self.assertEqual(res.state.gaps_seen, 1)
        self.assertIn("HOLD_HELD_DATA_GAP", res.state.last_intraday_note)

    def test_chase_guard_drop_guard_and_portfolio_crash_stop_buy(self):
        # 600001 涨 +7%（触发 +6% 防追高）；600002 跌 -7%（触发 -6% 急跌止买）；600003 正常 +1%（可买）
        plan, state = _plan_and_state(
            draft_targets={"600001": 0.10, "600002": 0.10, "600003": 0.10},
            prev_closes={"600001": 10.0, "600002": 10.0, "600003": 10.0},
        )
        res = self.agent.on_market_update(
            _batch(
                self.d, 9, 35, 5,
                {"600001": 10.70, "600002": 9.30, "600003": 10.10},
                pre_closes={"600001": 10.0, "600002": 10.0, "600003": 10.0},
            ),
            _exec_ctx(self.d, 9, 35),
            plan,
            state,
        )
        self.assertEqual(res.action, "REBALANCE")
        self.assertEqual(set(res.target_portfolio.weights), {"600003"})

        # 组合盘中实时权益较开盘跌 4%（>= 3%）-> 暂停全部新增买入（空仓则 HOLD）
        plan2, state2 = _plan_and_state(
            draft_targets={"600003": 0.10},
            opening_equity=1_000_000.0,
            prev_closes={"600003": 10.0},
        )
        res_drop = self.agent.on_market_update(
            _batch(self.d, 9, 35, 5, {"600003": 10.0}),
            _exec_ctx(self.d, 9, 35, equity=960_000.0),
            plan2,
            state2,
        )
        self.assertEqual(res_drop.action, "HOLD")
        self.assertEqual(res_drop.state.last_intraday_note, "HOLD_PORTFOLIO_DROP_STOP_BUY")

    def test_t1_sellable_floor_and_unknown_sellable_prevent_oversell(self):
        plan, state = _plan_and_state(
            draft_targets={"600003": 0.10},
            risk_caps={"600001": 0.0, "600002": 0.0},
            exits=["600001", "600002"],
        )
        held = {
            # 600001 持有 10000 股，仅 4000 股可卖 -> 至少保留 ~6000 股（>= 0.06）
            "600001": _pos("600001", qty=10000, price=10.0, weight=0.10, sellable=4000),
            # 600002 sellable_quantity=None -> 保守全额锁定 0.10
            "600002": _pos("600002", qty=10000, price=10.0, weight=0.10, sellable=None),
        }
        res = self.agent.on_market_update(
            _batch(self.d, 9, 35, 5, {"600001": 10.0, "600002": 10.0, "600003": 10.0}),
            _exec_ctx(self.d, 9, 35, positions=held),
            plan,
            state,
        )
        self.assertEqual(res.action, "REBALANCE")
        self.assertGreaterEqual(res.target_portfolio.weights["600001"], 0.06)
        self.assertAlmostEqual(res.target_portfolio.weights["600002"], 0.10, places=4)
        # 验证按 Runtime floor 规则绝不超卖
        qty_after = int(res.target_portfolio.weights["600001"] * 1_000_000.0 / 10.0 / 100.0) * 100
        self.assertLessEqual(10000 - qty_after, 4000)

    def test_rejection_cooldown_extra_buffer_scheduled_in_flight_and_cutoff(self):
        plan, state = _plan_and_state(
            draft_targets={"600001": 0.50, "600002": 0.50},
            effective_budget=1.0,
        )
        prices = {"600001": 10.0, "600002": 10.0}
        r1 = self.agent.on_market_update(_batch(self.d, 9, 35, 5, prices), _exec_ctx(self.d, 9, 35), plan, state)
        self.assertEqual(r1.action, "REBALANCE")

        # 09:40 收到 INSUFFICIENT_CASH 拒单 -> 冷却 2 轮 + 额外现金缓冲 +2%（合计 3% 缓冲 -> 上限 0.97）
        fb_rej = ExecutionFeedback(
            request_id="req-1",
            status=ExecutionStatus.REJECTED,
            requested_portfolio=r1.target_portfolio,
            decision_time=datetime(2026, 12, 4, 9, 35, tzinfo=BEIJING),
            decision_market_sequence=5,
            scheduled_for=datetime(2026, 12, 4, 9, 37, tzinfo=BEIJING),
            executed_at=None,
            execution_prices=None,
            applied_portfolio=None,
            rejection=ExecutionRejection(code="INSUFFICIENT_CASH", message="short cash", symbols=("600001", "600002")),
        )
        r_cd1 = self.agent.on_market_update(_batch(self.d, 9, 40, 10, prices), _exec_ctx(self.d, 9, 40, feedback=fb_rej), plan, r1.state)
        self.assertEqual(r_cd1.action, "HOLD")
        self.assertEqual(r_cd1.state.rebalance_rejected_count, 1)
        self.assertAlmostEqual(r_cd1.state.extra_cash_buffer, 0.02, places=5)
        self.assertEqual(r_cd1.state.cooldown_rounds, 1)

        r_cd2 = self.agent.on_market_update(_batch(self.d, 9, 45, 15, prices), _exec_ctx(self.d, 9, 45), plan, r_cd1.state)
        self.assertEqual(r_cd2.action, "HOLD")
        self.assertEqual(r_cd2.state.cooldown_rounds, 0)

        # 09:50 冷却完毕自动重试，且总权重已自动收紧到 0.97
        r_retry = self.agent.on_market_update(_batch(self.d, 9, 50, 20, prices), _exec_ctx(self.d, 9, 50), plan, r_cd2.state)
        self.assertEqual(r_retry.action, "REBALANCE")
        self.assertAlmostEqual(sum(r_retry.target_portfolio.weights.values()), 0.97, places=4)

        # 14:45 临近收盘截止，即使未成交也不发单
        r_retry.state.pending_request_in_flight = False
        r_late = self.agent.on_market_update(_batch(self.d, 14, 45, 225, prices), _exec_ctx(self.d, 14, 45), plan, r_retry.state)
        self.assertEqual(r_late.action, "HOLD")
        self.assertEqual(r_late.state.last_intraday_note, "HOLD_AFTER_CLOSE_CUTOFF")

    def test_full_46_round_daycheck_simulation_executes_once_at_0935_with_zero_rejections(self):
        import tempfile
        from arena_sdk.daycheck import run_day_simulation
        from scripts.pool_fixtures import FixtureData
        from tests.test_v11_pipeline import _add_v11_fixture_tables

        client = _add_v11_fixture_tables(FixtureData(500))
        # FixtureData 默认日成交额为 100 万元（< 1000 万 ADV 流动性护栏），放大至真实中证 500 级别的 1 亿元/日
        bars_df = client.frames["market.stock.daily_bars"].copy()
        bars_df["amount"] = bars_df["amount"] * 100.0
        client.frames["market.stock.daily_bars"] = bars_df
        with tempfile.TemporaryDirectory() as tmp:
            report = run_day_simulation(
                str(ROOT / "submission"),
                data_port=client,
                llm="deterministic",
                trading_date=date(2026, 11, 20),
                universe=500,
                out_dir=tmp,
            )
        self.assertEqual(report.overall, "PASS")
        self.assertEqual(report.stages["prepare_daily"], "PASS")
        self.assertEqual(report.stages["initialize_execution"], "PASS")
        self.assertEqual(len(report.decisions), 46)
        rebalances = [d for d in report.decisions if d.action == "REBALANCE"]
        rejections = [d for d in report.decisions if d.feedback_status == "REJECTED"]
        executions = [d for d in report.decisions if d.feedback_status == "EXECUTED"]
        # 必须在 09:35（第 0 轮）发起唯一一次主调仓，第 1 轮（09:40）成交，随后 45 轮严格静默 HOLD，0 次拒单
        # 注：arena_sdk 会在后续每轮持续透传最新终态 execution_feedback，因此第 1~45 轮均可见 EXECUTED。
        self.assertEqual(len(rebalances), 1)
        self.assertEqual(rebalances[0].number, 0)
        self.assertEqual(report.decisions[1].feedback_status, "EXECUTED")
        self.assertTrue(all(d.action == "HOLD" for d in report.decisions[1:]))
        self.assertEqual(len(rejections), 0)
        self.assertGreater(len(report.decisions[-1].position_symbols), 0)

    def test_max_submits_per_day_and_unexpected_exception_fallback(self):
        plan, state = _plan_and_state(draft_targets={"600001": 0.10})
        state.rebalance_submitted_count = 3
        r_cap = self.agent.on_market_update(
            _batch(self.d, 10, 0, 30, {"600001": 10.0}),
            _exec_ctx(self.d, 10, 0),
            plan,
            state,
        )
        self.assertEqual(r_cap.action, "HOLD")
        self.assertEqual(r_cap.state.last_intraday_note, "HOLD_MAX_SUBMITS_REACHED")

        # 最外层异常兜底：传入损坏 Plan 仍安全 HOLD 不崩溃
        class BrokenPlan:
            @property
            def eligible_csv(self):
                raise RuntimeError("boom")

        state2 = State(trading_enabled=True, rebalance_mode="DAILY_BUILD", effective_budget=0.80, draft_target_weights={"600001": 0.10})
        r_err = self.agent.on_market_update(
            _batch(self.d, 9, 35, 5, {"600001": 10.0}),
            _exec_ctx(self.d, 9, 35),
            BrokenPlan(),
            state2,
        )
        self.assertEqual(r_err.action, "HOLD")
        self.assertIn("ON_MARKET_UPDATE_ERROR", r_err.state.last_intraday_note)


if __name__ == "__main__":
    unittest.main()
