"""财报可见时间、三类互斥、真实日历窗口、候选衔接与SDK线上尺寸。"""

from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pool_fixtures import FixtureData
from submission.stock_pool import (ADJUSTMENTS, BARS, BENCHMARK, BEIJING, FLOW, INCOME, LABELS, POOL, STYLE,
                                   PoolDataError, SchoolPoolData, _weekly_anchors, attach_event_candidates,
                                   build_classified_pool, change_strength, classify_instrument,
                                   classify_styles, growth_metrics, index_snapshot, market_metrics,
                                   percentiles, select_pool, select_research_universe, unique_rows)
from submission.agent import Plan, to_plan
from arena_sdk.payload import PayloadLimits, encode_payload, readonly_plan_view


AS_OF = datetime(2026, 11, 20, tzinfo=BEIJING)
TEST_POOL = replace(POOL, expected_members=6, target_size=2, reserve_size=2, buffer_rank=4)
TEST_STYLE = replace(STYLE, min_reference_count=4)


class ClassifiedPoolTest(unittest.TestCase):
    def setUp(self):
        self.data = FixtureData()

    def result(self):
        return build_classified_pool(self.data, AS_OF.date(), AS_OF, pool=TEST_POOL, style=TEST_STYLE)

    def market(self, as_of=date(2026, 11, 19)):
        f = self.data.frames
        return market_metrics(f[BARS], f[ADJUSTMENTS], f[FLOW], self.data.symbols,
                              self.data.sessions, as_of, TEST_POOL, TEST_STYLE)

    def test_end_to_end_replay_and_plan_do_not_submit_orders(self):
        result = self.result()
        self.assertEqual(len(result["base_pool"]), 2)
        self.assertEqual(len(result["reserve_pool"]), 2)
        self.assertFalse(set(result["base_pool"]) & set(result["reserve_pool"]))
        self.assertEqual(result["weekly_replay"][-1]["decision_date"], "2026-11-16")
        self.assertEqual(result["price_date"], "2026-11-19")
        self.assertEqual(len(result["weekly_replay"]), 4)
        self.assertEqual({r["style"] for r in result["classifications"].values()}, set(LABELS))
        self.assertTrue(all(r["data_status"] == "READY" for r in result["classifications"].values()))
        plan = to_plan(result)
        self.assertEqual(plan.status, "RESEARCH_READY")
        self.assertFalse(plan.portfolio_ready)
        self.assertEqual(plan.target_weights, {})
        self.assertEqual(self.result(), result)

    def test_stock_identity_does_not_invent_dividend_status_or_enable_etf(self):
        result = self.result()
        self.assertFalse(result["etf_new_positions_allowed"])
        self.assertFalse(result["category_limits_applied"])
        for row in result["classifications"].values():
            self.assertEqual(row["instrument_type"], "STOCK")
            self.assertEqual(row["dividend_status"], "DATA_PENDING")
            self.assertTrue(row["scope_eligible"])
        plan = to_plan(result)
        self.assertEqual(plan.stock_styles[0].instrument_type, "STOCK")
        self.assertFalse(plan.category_limits_applied)

    def test_dividend_etf_separate_from_low_vol_stock_and_outside_course_scope(self):
        metadata = dict(name="名称不用于推断", instrument_type="ETF", fund_style="DIVIDEND",
                        source="FICTIONAL_VERIFIED_FUND_PROFILE", available_at="2026-11-18")
        row = classify_instrument(metadata, AS_OF)
        self.assertEqual(row["instrument_label"], "红利ETF")
        self.assertFalse(row["scope_eligible"])
        self.assertEqual(row["type_status"], "READY")
        with self.assertRaises(ValueError):
            select_research_universe([], ["510880"], self.data.symbols)

    def test_name_code_and_future_metadata_cannot_prove_dividend_etf(self):
        row = classify_instrument(dict(symbol="510880", name="红利ETF"), AS_OF)
        self.assertIsNone(row["instrument_type"])
        future = dict(instrument_type="ETF", fund_style="DIVIDEND", source="FICTIONAL_PROFILE",
                      available_at="2026-11-20")
        self.assertIsNone(classify_instrument(future, AS_OF)["instrument_type"])

    def test_stock_universe_and_etf_identity_conflict_is_not_normalized(self):
        metadata = dict(instrument_type="ETF", fund_style="OTHER", source="FICTIONAL_PROFILE",
                        available_at="2026-11-18")
        row = classify_instrument(metadata, AS_OF, stock_universe_member=True)
        self.assertEqual(row["type_status"], "DATA_PENDING")
        self.assertFalse(row["scope_eligible"])
        self.assertIn("STOCK_UNIVERSE_INSTRUMENT_CONFLICT", row["type_issues"])

    def test_low_volatility_is_not_dividend_and_explicit_false_is_not_missing(self):
        metadata = dict(instrument_type="STOCK", dividend_qualified=False, source="FICTIONAL_DIVIDEND_RULE",
                        available_at="2026-11-18")
        row = classify_instrument(metadata, AS_OF, stock_universe_member=True)
        self.assertEqual(row["dividend_status"], "NOT_QUALIFIED")
        metadata["dividend_qualified"] = True
        self.assertEqual(classify_instrument(metadata, AS_OF)["dividend_status"], "CONFIRMED")

    def test_failed_network_report_replaces_stale_success_without_claiming_bad_data(self):
        import tempfile
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT / "scripts"))
        from check_classified_pool import main
        from research_common import ResearchError
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "output/classified-pool"
            out.mkdir(parents=True)
            (out / "research-result.json").write_text('{"completed": true}')
            with patch("check_classified_pool.ROOT", root), patch("sys.argv", ["check", "--research"]), \
                 patch("research_common.settings", return_value={}), \
                 patch("research_common.preflight", side_effect=ResearchError("NETWORK_TIMEOUT")), \
                 patch("research_common.connect") as connection, patch("builtins.print"):
                self.assertEqual(main(), 2)
                connection.assert_not_called()
            import json
            result = json.loads((out / "research-result.json").read_text())
            self.assertFalse(result["completed"])
            self.assertEqual(result["failure_stage"], "network_preflight")
            self.assertEqual(result["classifications"], {})
            self.assertFalse(result["report_visibility_verified"])

    def test_data_requests_obey_school_filters_and_do_not_request_pe(self):
        self.result()
        for r in self.data.requests:
            self.assertNotIn("pe", {f.lower() for f in r.fields})
            self.assertNotEqual(r.resource_id, INCOME)
            if r.resource_id == "reference.market.trading_calendar":
                self.assertIsNone(r.start_date)

    def test_news_candidate_reuses_e_reference_even_if_outside_base_and_reserve(self):
        result = self.result()
        candidate = next(s for s in result["eligible"] if s not in result["base_pool"] + result["reserve_pool"])
        requests = len(self.data.requests)
        attached = attach_event_candidates(result, [candidate])
        self.assertEqual(len(self.data.requests), requests)
        self.assertIn(candidate, attached["daily_research_universe"])
        self.assertEqual(attached["classifications"][candidate]["reference_count"], 6)
        self.assertIn(candidate, [s.symbol for s in to_plan(attached).stock_styles])
        self.assertEqual(result["event_candidates"], [])

    def test_candidate_constraints_and_zero_candidates(self):
        self.assertEqual(select_research_universe(["600000"], [], self.data.symbols), ["600000"])
        for candidates in (["600000"], ["999999"], self.data.symbols):
            with self.assertRaises(ValueError):
                select_research_universe(["600000"], candidates, self.data.symbols)

    def test_ttm_does_not_add_cumulative_quarters(self):
        growth = growth_metrics(self.data.frames[INCOME], self.data.symbols, AS_OF)
        self.assertEqual(growth["600005"]["revenue_ttm"], 140.)
        self.assertEqual(growth["600005"]["revenue_prior_ttm"], 100.)
        self.assertAlmostEqual(growth["600005"]["revenue_change"], 40/240)
        self.assertEqual(len(growth["600005"]["report_inputs"]), 5)

    def test_annual_ttm_is_annual_not_four_times_annual(self):
        frame = self.data.frames[INCOME]
        growth = growth_metrics(frame[frame.Accper.map(lambda d: d.month == 12)], self.data.symbols, AS_OF)
        self.assertEqual(growth["600001"]["revenue_ttm"], 100.)

    def test_date_only_disclosure_is_not_visible_early_that_day(self):
        growth = growth_metrics(self.data.frames[INCOME], self.data.symbols,
                                datetime(2026, 10, 30, 7, tzinfo=BEIJING))
        self.assertEqual(growth["600001"]["report_period"], "2025-12-31")

    def test_missing_disclosure_does_not_get_backdated_to_period_end(self):
        frame = self.data.frames[INCOME].copy()
        frame["DeclareDate"] = None
        empty = growth_metrics(frame, self.data.symbols, AS_OF)
        self.assertTrue(any("AVAILABLE_AT_MISSING" in x for x in empty["600001"]["issues"]))
        after = growth_metrics(frame, self.data.symbols, AS_OF, AS_OF-timedelta(days=1))
        self.assertEqual(after["600001"]["issues"], [])
        before = growth_metrics(frame, self.data.symbols, AS_OF-timedelta(days=2), AS_OF-timedelta(days=1))
        self.assertTrue(before["600001"]["issues"])

    def test_correction_needs_version_observation_time(self):
        frame = self.data.frames[INCOME].copy()
        frame["IfCorrect"] = "1"
        empty = growth_metrics(frame, self.data.symbols, AS_OF)
        self.assertTrue(empty["600001"]["issues"])
        fixed = growth_metrics(frame, self.data.symbols, AS_OF, AS_OF-timedelta(days=1))
        self.assertEqual(fixed["600001"]["issues"], [])

    def test_duplicate_conflicting_financial_version_is_not_last_wins(self):
        frame = self.data.frames[INCOME].copy()
        other = frame.iloc[[0]].copy()
        other["B001100000"] = "9999"
        result = growth_metrics(pd.concat([frame, other]), self.data.symbols, AS_OF)
        self.assertTrue(any("VERSION_CONFLICT" in x for x in result["600000"]["issues"]))

    def test_negative_profit_improvement_is_not_profitability(self):
        self.assertAlmostEqual(change_strength(-10., -20.), 1/3)
        self.assertEqual(change_strength(0., 0.), 0.)
        frame = self.data.frames[INCOME].copy()
        frame["B002000101"] = frame.B002000101.astype(float).map(lambda x: str(-100.+x))
        growth = growth_metrics(frame, self.data.symbols, AS_OF)
        self.assertEqual(growth["600005"]["profit_status"], "持续非盈利")
        self.assertGreater(growth["600005"]["profit_change"], 0.)

    def test_missing_is_not_other_and_small_reference_is_not_authoritative(self):
        metrics = {s: dict(volatility=.2, downside_beta=1.) for s in self.data.symbols}
        metrics["600000"]["volatility"] = None
        result = classify_styles(self.data.symbols, metrics, TEST_STYLE)
        self.assertIsNone(result["600000"]["style"])
        self.assertEqual(result["600000"]["data_status"], "DATA_PENDING")
        self.assertEqual(result["600001"]["style"], "STANDARD")
        result = classify_styles(self.data.symbols, metrics, STYLE)
        self.assertTrue(all(r["style"] is None for r in result.values()))

    def test_known_downside_slopes_and_weekly_cutoff(self):
        result = self.result()
        for i, stock in enumerate(self.data.symbols):
            row = result["classifications"][stock]
            self.assertAlmostEqual(row["downside_beta"], (.001 + .004*i/5) / .008)
            self.assertEqual(row["price_date"], "2026-11-13")
        monday = AS_OF - timedelta(days=4)
        earlier = build_classified_pool(self.data, monday.date(), monday, pool=TEST_POOL, style=TEST_STYLE)
        self.assertEqual(earlier["classifications"], result["classifications"])

    def test_bad_benchmark_does_not_create_normal_classifications(self):
        frame = self.data.frames[BENCHMARK]
        for closes, issue in [(101., "INDEX_DOWN_SESSIONS_INSUFFICIENT"),
                              (99., "INDEX_DOWN_RETURN_VARIANCE_ZERO")]:
            self.data.frames[BENCHMARK] = frame.assign(close=closes)
            for row in self.result()["classifications"].values():
                self.assertIsNone(row["style"])
                self.assertIn(issue, row["issues"])
        self.data.frames[BENCHMARK] = frame[frame.trading_date != date(2026, 11, 13)]
        self.assertIn("INDEX_RETURN_WINDOW_INCOMPLETE", self.result()["classifications"]["600000"]["issues"])


    def test_thresholds_are_inclusive_and_ties_share_category(self):
        values = [1, 2, 3, 4, 4, 6, 7, 7, 9, 10]
        metrics = {str(i): dict(volatility=x, downside_beta=x) for i, x in enumerate(values)}
        result = classify_styles(list(metrics), metrics, TEST_STYLE)
        self.assertEqual(result["3"]["volatility_percentile"], .4)
        self.assertEqual(result["6"]["downside_beta_percentile"], .7)
        self.assertEqual([r["style"] for r in result.values()],
                         ["DEFENSIVE"] * 5 + ["STANDARD"] + ["HIGH_RISK"] * 4)

    def test_midweek_addition_and_excluded_member_remain_traceable(self):
        universe = self.data.frames["reference.stock.index_universe_daily"]
        new = universe[universe.trading_date == date(2026, 10, 30)].copy()
        new.loc[new.symbol == "600000", "symbol"] = "610000"
        new["trading_date"] = date(2026, 11, 18)
        self.data.frames["reference.stock.index_universe_daily"] = pd.concat([universe, new])
        result = self.result()
        row = result["classifications"]["610000"]
        self.assertIsNone(row["style"])
        self.assertFalse(row["scope_eligible"])
        self.assertIn("NEW_MEMBER_AWAITING_WEEKLY_CLASSIFICATION", row["issues"])
        self.assertNotIn("600000", result["classifications"])

    def test_suspension_and_invalid_adjustment_do_not_look_defensive(self):
        key = (self.data.frames[BARS].symbol == "600000") & (self.data.frames[BARS].trading_date == date(2026, 11, 13))
        self.data.frames[BARS].loc[key, "amount"] = 0.
        self.data.frames[ADJUSTMENTS].loc[
            (self.data.frames[ADJUSTMENTS].symbol == "600001") &
            (self.data.frames[ADJUSTMENTS].trading_date == date(2026, 11, 13)), "adjustment_factor"] = float("nan")
        result = self.result()
        for stock in ["600000", "600001"]:
            self.assertIn("STOCK_RISK_WINDOW_INCOMPLETE", result["classifications"][stock]["issues"])
        self.assertTrue(all(r["style"] is None for r in result["classifications"].values()))

    def test_equal_metrics_do_not_get_arbitrary_different_categories(self):
        self.assertEqual(set(percentiles({s: 2. for s in self.data.symbols}).values()), {.5})

    def test_missing_flow_not_high_score_and_old_data_identity_separate_from_failed_trend(self):
        f = self.data.frames[FLOW]
        self.data.frames[FLOW] = f[~((f.symbol == "600005") & (f.trading_date == date(2026, 11, 19)))]
        metrics = self.market()
        self.assertEqual(metrics["600005"]["status"], "DATA_PENDING")
        self.assertNotIn("rank", metrics["600005"])
        base, _ = select_pool(metrics, self.data.symbols, config=TEST_POOL)
        self.assertNotIn("600005", base)
        metrics["600004"]["status"] = "TREND_REJECTED"
        base, _ = select_pool(metrics, self.data.symbols, ["600005", "600004"], TEST_POOL)
        self.assertIn("600005", base)
        self.assertNotIn("600004", base)

    def test_stale_quote_is_not_latest_and_future_factor_cannot_backfill(self):
        f = self.data.frames[BARS]
        self.data.frames[BARS] = f[~((f.symbol == "600005") & (f.trading_date == date(2026, 11, 19)))]
        self.assertIn("EXACT_PRICE_WINDOW_INCOMPLETE", self.market()["600005"]["issues"])
        self.data = FixtureData()
        f = self.data.frames[ADJUSTMENTS]
        self.data.frames[ADJUSTMENTS] = f[~((f.symbol == "600005") & (f.trading_date < date(2026, 10, 1)))]
        self.assertIn("CAUSAL_ADJUSTMENT_WINDOW_INCOMPLETE", self.market()["600005"]["issues"])

    def test_latest_snapshot_not_union_and_incomplete_new_snapshot_not_hidden(self):
        frame = pd.DataFrame([dict(symbol="600000", trading_date=date(2026, 9, 30), is_csi500="1"),
                              dict(symbol="600001", trading_date=date(2026, 10, 30), is_csi500="1")])
        self.assertEqual(index_snapshot(frame, AS_OF.date(), 1)[0], ["600001"])
        with self.assertRaises(PoolDataError):
            index_snapshot(frame, AS_OF.date(), 2)

    def test_first_session_not_monday_is_weekly_anchor(self):
        days = [date(2026, 11, 17), date(2026, 11, 18)]
        self.assertEqual(_weekly_anchors(days, days[-1], 4), [days[0]])

    def test_empty_symbol_list_is_not_all_market(self):
        reader = SchoolPoolData(self.data)
        self.assertTrue(reader.dated(BARS, ("symbol", "trading_date", "close"), AS_OF.date(), AS_OF.date(), []).empty)
        self.assertEqual(self.data.requests, [])

    def test_market_duplicate_conflict_is_explicit(self):
        frame = self.data.frames[BARS].iloc[[0, 0]].copy()
        frame.iloc[1, frame.columns.get_loc("close")] = 999.
        with self.assertRaises(PoolDataError):
            unique_rows(frame, ["symbol", "trading_date"])

    def test_sdk_plan_with_500_eligible_meets_course_256_item_limit(self):
        result = self.result()
        plan = to_plan(result)
        plan.eligible_csv = ",".join(f"{i:06d}" for i in range(500))
        plan.eligible_count = 500
        limits = PayloadLimits(profile_id="course", profile_version="1", max_plan_bytes=10_000_000,
            max_state_bytes=10_000_000, max_nesting_depth=16, max_collection_items=256,
            max_mapping_items=256, max_string_bytes=512*1024)
        encoded = encode_payload(plan, limits=limits)
        self.assertLess(encoded.payload_size_bytes, 100_000)
        frozen = readonly_plan_view(plan, limits=limits)
        with self.assertRaises(Exception):
            frozen.status = "CHANGED"

    def test_actual_news_ranking_interface_preserves_classifier_without_extra_style_bonus(self):
        from news import evaluate_news_events
        result = self.result()
        scores = {s: float(i) for i, s in enumerate(result["base_pool"])}
        news = evaluate_news_events({"events": []}, AS_OF.date().isoformat(),
            [d.isoformat() for d in self.data.sessions], {}, {}, result["eligible"], result["base_pool"],
            factor_scores=lambda stocks: {s: scores[s] for s in stocks})
        candidates = [r["symbol"] for r in news["candidate_decisions"]["selected"]]
        final = attach_event_candidates(result, candidates)
        self.assertEqual(set(final["daily_research_universe"]), set(news["daily_research_universe"]))
        for row in news["ranking"]["ranked_all"]:
            self.assertEqual(row["combined_score"], scores[row["symbol"]])


if __name__ == "__main__":
    unittest.main()
