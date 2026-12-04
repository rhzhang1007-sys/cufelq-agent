"""A12 V11 第一部分（夜间研究）拆分模块与 Agent 端到端离线验证。"""
from __future__ import annotations

import json
import math
import sys
import types
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arena_sdk.payload import PayloadLimits, encode_payload, readonly_plan_view
from scripts.pool_fixtures import FixtureData
from submission.agent import Agent, Plan, feedback_text, get_eligible
from submission.factors import (
    BALANCE_RESOURCE,
    CASHFLOW_RESOURCE,
    INCOME_RESOURCE,
    build_adjusted_panels,
    build_csmar_fundamentals,
    combine_with_news,
    compute_raw_factors,
    hybrid_industry_percentiles,
    score_universe,
)
from submission.news import (
    NEWS_RESOURCE,
    build_news_carryover_payload,
    build_news_price_inputs,
    compute_remaining_planning_seconds,
    extract_long_window_risk_events,
    fetch_course_news,
    fetch_long_window_risk_articles,
    parse_planning_news_carryover,
    run_news_pipeline,
    score_event,
)
from submission.portfolio import (
    apply_index_overheat_cap,
    compute_portfolio_dd_cap,
    compute_stock_risk_controls,
    continuous_budget,
)
from submission.stock_pool import BEIJING, POOL, STYLE, eligible_members, market_metrics

AS_OF = datetime(2026, 11, 20, 6, 30, tzinfo=BEIJING)


def _add_v11_fixture_tables(data: FixtureData) -> FixtureData:
    """为 FixtureData 补充 high 列与 CSMAR 资产负债表、现金流量表，支持完整 V11 测试。"""
    bars = data.frames["market.stock.daily_bars"].copy()
    bars["high"] = bars["close"] * 1.02
    data.frames["market.stock.daily_bars"] = bars

    bal_rows, cf_rows = [], []
    for i, s in enumerate(data.symbols):
        for period, factor in (
            (date(2024, 9, 30), 0.75),
            (date(2024, 12, 31), 1.00),
            (date(2025, 9, 30), 0.75),
            (date(2025, 12, 31), 1.00),
            (date(2026, 9, 30), 0.80 + 0.01 * (i % 5)),
        ):
            declared = (period + timedelta(days=30 if period.month == 9 else 100)).isoformat()
            bal_rows.append(dict(
                Stkcd=s, Accper=period, Typrep="A", DeclareDate=declared, IfCorrect="0",
                A001000000=str(1000.0), A002000000=str(400.0 + (i % 7) * 20.0),
                A003000000=str(600.0), A003100000=str(500.0),
            ))
            cf_rows.append(dict(
                Stkcd=s, Accper=period, Typrep="A", DeclareDate=declared, IfCorrect="0",
                C001000000=str((80.0 + (i % 10) * 5.0) * factor),
            ))
    data.frames[BALANCE_RESOURCE] = pd.DataFrame(bal_rows)
    data.frames[CASHFLOW_RESOURCE] = pd.DataFrame(cf_rows)
    # 补充少量课程新闻记录（前一日发布）
    data.frames[NEWS_RESOURCE] = pd.DataFrame([
        dict(
            published_date=date(2026, 11, 19),
            document_id="doc-001",
            title="虚构公司0签订重大合同占营收15%",
            url="https://finance.eastmoney.com/a/202611190001.html",
            content="虚构公司0公告称新签重大供货合同，金额占营收15%，预计增厚当期利润。",
        ),
        dict(
            published_date=date(2026, 11, 18),
            document_id="doc-002",
            title="虚构公司1净利润同比增长30%",
            url="https://finance.eastmoney.com/a/202611180002.html",
            content="虚构公司1发布业绩快报，归母净利润同比增长30%。",
        ),
    ])
    return data


class V11SplitModulesTest(unittest.TestCase):
    def test_submission_five_business_files_converged(self):
        sub = ROOT / "submission"
        for name in ("stock_pool.py", "factors.py", "news.py", "portfolio.py", "agent.py"):
            self.assertTrue((sub / name).is_file(), f"Missing submission/{name}")
        for legacy in ("news_config.py", "news_prompts.py", "news_batches.py", "news_policy.py", "news_pipeline.py"):
            self.assertFalse((sub / legacy).exists(), f"Legacy split file still present: {legacy}")
        if (ROOT / "factors.py").is_file():
            self.assertEqual((ROOT / "factors.py").read_text(encoding="utf-8"),
                             (sub / "factors.py").read_text(encoding="utf-8"))

    def test_mainboard_and_st_filtering(self):
        secs = pd.DataFrame([
            dict(symbol="600000", name="正常主板", listing_start_date=date(2020, 1, 1), listing_end_date=None),
            dict(symbol="000001", name="正常深主", listing_start_date=date(2020, 1, 1), listing_end_date=None),
            dict(symbol="300001", name="创业板票", listing_start_date=date(2020, 1, 1), listing_end_date=None),
            dict(symbol="688001", name="科创板票", listing_start_date=date(2020, 1, 1), listing_end_date=None),
            dict(symbol="600002", name="*ST风险", listing_start_date=date(2020, 1, 1), listing_end_date=None),
        ])
        valid, issues = eligible_members(
            ["600000", "000001", "300001", "688001", "600002"], secs, date(2026, 11, 20),
            mainboard_only=True, exclude_st=True,
        )
        self.assertEqual(valid, ["600000", "000001"])
        self.assertEqual(issues["300001"], "NON_MAINBOARD_EXCLUDED")
        self.assertEqual(issues["688001"], "NON_MAINBOARD_EXCLUDED")
        self.assertEqual(issues["600002"], "ST_EXCLUDED")

    def test_style_reference_coverage_uses_eligible_denominator_not_raw_csi500(self):
        # 回归测试（2026-12-01 真库实测发现）：中证 500 含约 30% 创业板/科创板，
        # mainboard_only=True 剔除后，分类 80% 参照覆盖分母须为合格主板股而非全量 500。
        from submission.stock_pool import build_classified_pool

        data = FixtureData(10)
        # 将其中 3 只（30%）改为创业板 300xxx，剩余 7 只为主板 600xxx
        rename = {data.symbols[i]: f"300{i:03d}" for i in range(7, 10)}
        for key, df in list(data.frames.items()):
            if "symbol" in df.columns:
                df = df.copy()
                df["symbol"] = df["symbol"].replace(rename)
                data.frames[key] = df
        pool_cfg = replace(POOL, expected_members=10, target_size=4, reserve_size=3, buffer_rank=6)
        style_cfg = replace(STYLE, min_reference_count=5, min_reference_fraction=0.80)
        res = build_classified_pool(data, date(2026, 11, 20), AS_OF, pool=pool_cfg, style=style_cfg)
        self.assertEqual(len(res["eligible"]), 7)
        ready_mainboard = [s for s in res["eligible"] if res["classifications"][s]["data_status"] == "READY"]
        self.assertEqual(len(ready_mainboard), 7)
        for s in rename.values():
            self.assertEqual(res["classifications"][s]["data_status"], "DATA_PENDING")
            self.assertIn("NON_MAINBOARD_EXCLUDED", res["classifications"][s]["issues"])

    def test_csmar_fundamentals_ttm_and_no_lookahead(self):
        data = _add_v11_fixture_tables(FixtureData(6))
        fdf, issues = build_csmar_fundamentals(
            data.frames[BALANCE_RESOURCE],
            data.frames[INCOME_RESOURCE],
            data.frames[CASHFLOW_RESOURCE],
            data.symbols,
            AS_OF,
        )
        self.assertEqual(issues, {})
        # 600001: revenue_ttm=100, profit_ttm=10, eq_parent=500 -> roe_clean = 10/500*100 = 2.0
        self.assertAlmostEqual(float(fdf.loc["600001", "roe_clean"]), 2.0, places=4)
        self.assertGreater(float(fdf.loc["600001", "cfoa"]), 0.0)
        self.assertLess(float(fdf.loc["600001", "low_lev"]), 0.0)

        # 缺失 DeclareDate 且无 first_observed_at 时绝不回填季末
        inc_no_decl = data.frames[INCOME_RESOURCE].copy()
        inc_no_decl["DeclareDate"] = None
        fdf_missing, miss_issues = build_csmar_fundamentals(
            data.frames[BALANCE_RESOURCE], inc_no_decl, data.frames[CASHFLOW_RESOURCE],
            data.symbols, AS_OF,
        )
        self.assertTrue(math.isnan(float(fdf_missing.loc["600001", "roe_clean"])))
        self.assertTrue(any("REPORT_AVAILABLE_AT_MISSING" in x for x in miss_issues["600001"]))

        # 线上实盘传入可信首次采集时间 first_observed_at=AS_OF 时，缺失 DeclareDate 的已发布快照可正常计算 ROE
        fdf_live, _ = build_csmar_fundamentals(
            data.frames[BALANCE_RESOURCE], inc_no_decl, data.frames[CASHFLOW_RESOURCE],
            data.symbols, AS_OF, first_observed_at=AS_OF,
        )
        self.assertAlmostEqual(float(fdf_live.loc["600001", "roe_clean"]), 2.0, places=4)

    def test_industry_neutralization_and_missing_factor_renormalization(self):
        vals = {f"60000{i}": float(i) for i in range(6)}
        pct_no_ind, cov_no_ind = hybrid_industry_percentiles(vals, industries=None)
        self.assertFalse(cov_no_ind["neutralization_applied"])
        self.assertEqual(cov_no_ind["reason"], "INDUSTRY_MAPPING_UNAVAILABLE")
        self.assertEqual(len(pct_no_ind), 6)

        inds = {s: "SW_A" for s in vals}
        _, cov_ind = hybrid_industry_percentiles(vals, industries=inds, min_members=4)
        self.assertTrue(cov_ind["neutralization_applied"])

        # 缺因子按有效权重归一化，不悄然填 0.5
        raw = {
            "low_vol": {"600000": -0.10, "600001": -0.20},
            "amt_cv": {"600000": -0.10, "600001": -0.20},
            "rev_20": {"600000": 0.10, "600001": -0.10},
            "rel_amt": {"600000": -0.8, "600001": -1.2},
            "roe": {"600000": 15.0},  # 600001 缺失 roe
            "cfoa": {},  # 均缺失 cfoa
        }
        res = score_universe(raw, ["600000", "600001"], ["600000", "600001"], regime="FLAT", missing_policy="renormalize")
        self.assertIn("cfoa", res["missing_factors"]["600000"])
        self.assertIn("roe", res["missing_factors"]["600001"])
        # Plan E FLAT 权重：low_vol(0.25)+amt_cv(0.15)+rev_20(0.15)=0.55，roe=0.10，有效权重和=0.65
        self.assertAlmostEqual(res["scores"]["600000"], (0.55 * 0.75 + 0.10 * 0.50) / 0.65, places=6)
        # 600001 有效因子均排第二(0.25)，缺失的 roe/cfoa/ep_ttm/intraday_rev_20 按有效权重归一化，绝不被拉向 0.5
        self.assertAlmostEqual(res["scores"]["600001"], 0.25, places=6)

    def test_combine_with_news_rejects_legacy_percent_scale(self):
        combined = combine_with_news({"600000": 0.60}, {"600000": 0.50}, news_weight=0.30)
        self.assertAlmostEqual(combined["600000"], 0.75)
        with self.assertRaises(ValueError):
            combine_with_news({"600000": 0.60}, {"600000": 50.0})

    def test_combine_with_news_asymmetric_anti_pr_bias(self):
        # 负向保留 100% 权重、事件候选 C 正向保留 100% 权重、普通正向按 0.20 折扣抑制报喜不报忧噪音
        scores = {"600001": 0.60, "600002": 0.60, "600003": 0.60}
        news = {"600001": 0.50, "600002": 0.50, "600003": -0.50}
        combined = combine_with_news(
            scores,
            news,
            news_weight=0.10,
            positive_scale=0.20,
            negative_scale=1.00,
            candidate_positive_scale=1.00,
            event_candidates=("600002",),
        )
        self.assertAlmostEqual(combined["600001"], 0.60 + 0.10 * 0.20 * 0.50)  # 普通正向折扣
        self.assertAlmostEqual(combined["600002"], 0.60 + 0.10 * 1.00 * 0.50)  # 候选 C 完整保留
        self.assertAlmostEqual(combined["600003"], 0.60 - 0.10 * 1.00 * 0.50)  # 负向避雷完整保留

    def test_stock_risk_controls_and_dd_and_overheat_caps(self):
        days = list(pd.bdate_range("2026-01-01", periods=25).date)
        close_mat = pd.DataFrame({
            "600000": [10.0] * 24 + [8.0],   # 相对高点 10.2 回撤 > 15% 且低于 MA20 -> risk_cap=0
            "600001": [10.0] * 20 + [10.0, 10.5, 11.0, 11.5, 12.0],  # 5日涨 20% -> no_increase
            "600002": [10.0] * 25,
        }, index=days)
        high_mat = close_mat * 1.02
        rc, ni, rr = compute_stock_risk_controls(close_mat, high_mat, ["600000", "600001", "600002"])
        self.assertEqual(rc, {"600000": 0.0})
        self.assertEqual(ni, {"600001"})
        self.assertIn("TECH_DD_20D_BELOW_MA20", rr["600000"])
        self.assertIn("TECH_OVERHEAT_5D", rr["600001"])

        # 组合回撤保险与指数 60 日过热限仓
        self.assertEqual(compute_portfolio_dd_cap([]), 1.0)
        self.assertEqual(compute_portfolio_dd_cap([1.0, 0.89]), 0.75)
        self.assertEqual(compute_portfolio_dd_cap([1.0, 0.84]), 0.60)
        idx = pd.Series([100.0] * 60 + [130.0])  # Plan E: >=28% 触发软限仓 85%
        capped, ret60, tag = apply_index_overheat_cap(idx, 0.95)
        self.assertAlmostEqual(capped, 0.85)
        self.assertEqual(tag, "SOFT_OVERHEAT_CAP")
        idx_hard = pd.Series([100.0] * 60 + [145.0])  # Plan E: >=42% 触发硬限仓 70%
        capped2, _, tag2 = apply_index_overheat_cap(idx_hard, 0.95)
        self.assertAlmostEqual(capped2, 0.70)
        self.assertEqual(tag2, "HARD_OVERHEAT_CAP")

    def test_plan_e_downside_vol_ep_and_intraday_rev_factors(self):
        # 1) 验证 Plan E 下行半波动率：牛市暴涨不误伤降仓，熊市暴跌第一时间降仓
        days = list(pd.bdate_range("2026-01-01", periods=75).date)
        bull_rets = np.array([0.04 if i % 5 == 0 else -0.004 for i in range(74)])
        bull_px = pd.Series(1000.0 * np.concatenate([[1.0], np.cumprod(1.0 + bull_rets)]), index=days)
        bear_rets = np.array([-0.03 if i % 4 == 0 else 0.003 for i in range(74)])
        bear_px = pd.Series(1000.0 * np.concatenate([[1.0], np.cumprod(1.0 + bear_rets)]), index=days)
        b_bull = continuous_budget(bull_px, days[-1], "UP", pos_mode="DOWNSIDE_VOL_TARGET")
        b_bear = continuous_budget(bear_px, days[-1], "DOWN", pos_mode="DOWNSIDE_VOL_TARGET")
        self.assertGreater(b_bull, 0.90)
        self.assertLess(b_bear, 0.70)

        # 2) 验证 Plan E 新增 ep_ttm 与 intraday_rev_20 计算方向正确
        cmat = pd.DataFrame({
            "600001": np.full(70, 10.0),
            "600002": np.full(70, 10.0),
        }, index=days[:70])
        omat = pd.DataFrame({
            "600001": np.full(70, 10.2),  # 每天日内收阴 (close<open) -> intraday_rev_20 为正（洗盘反转加分）
            "600002": np.full(70, 9.8),   # 每天日内拉高 (close>open) -> intraday_rev_20 为负
        }, index=days[:70])
        amat = pd.DataFrame({"600001": np.full(70, 5e7), "600002": np.full(70, 5e7)}, index=days[:70])
        fdf = pd.DataFrame({
            "roe_clean": [12.0, 12.0],
            "cfoa": [0.06, 0.06],
            "net_profit_ttm": [2e8, -5e7],
            "paid_in_capital": [2e8, 2e8],
        }, index=["600001", "600002"])
        raw = compute_raw_factors(
            cmat, amat, ["600001", "600002"],
            fundamentals=fdf, open_mat=omat, raw_closes={"600001": 10.0, "600002": 10.0},
        )
        self.assertGreater(raw["intraday_rev_20"]["600001"], raw["intraday_rev_20"]["600002"])
        self.assertAlmostEqual(raw["ep_ttm"]["600001"], 0.10, places=6)
        self.assertAlmostEqual(raw["ep_ttm"]["600002"], -0.05, places=6)

    def test_dynamic_time_budget_and_four_tier_news_degradation(self):
        # 1) 沙箱 900s（1203 手册 §2.4 硬上限）与 07:15 截止双重约束
        rem_early = compute_remaining_planning_seconds(
            100.0, run_time=datetime(2026, 11, 20, 1, 0, tzinfo=BEIJING),
            trading_date=date(2026, 11, 20), clock=lambda: 150.0,
        )
        self.assertAlmostEqual(rem_early, 805.0)  # 900 - 45 - 50
        rem_near_deadline = compute_remaining_planning_seconds(
            100.0, run_time=datetime(2026, 11, 20, 7, 10, tzinfo=BEIJING),
            trading_date=date(2026, 11, 20), clock=lambda: 110.0,
        )
        self.assertAlmostEqual(rem_near_deadline, 245.0)  # 300 - 45 - 10

        # 2) 四级大响应降级：Day1全正文 / Day2最小正文 / Day3降级仅标题 / Day4单日失败跳过
        class FakeErr(Exception):
            def __init__(self, code, msg=""):
                self.error_info = types.SimpleNamespace(code=code, message=msg)

        class FakeNewsClient:
            def query(self, req):
                d = req.start_date
                has_content = "content" in req.fields
                has_url = "url" in req.fields
                if d == date(2026, 11, 10):
                    df = pd.DataFrame([dict(published_date=d, document_id="d1", title="新闻1", url="u1", content="正文1")])
                    return types.SimpleNamespace(iter_batches=lambda: iter([df[list(req.fields)]]))
                if d == date(2026, 11, 11):
                    if has_content and has_url:
                        raise FakeErr("DATA_RESULT_TOO_LARGE", "5291005 > 5000000")
                    df = pd.DataFrame([dict(published_date=d, document_id="d2", title="新闻2", content="正文2")])
                    return types.SimpleNamespace(iter_batches=lambda: iter([df[list(req.fields)]]))
                if d == date(2026, 11, 12):
                    if has_content:
                        raise FakeErr("DATA_RESULT_TOO_LARGE", "5018005 > 5000000")
                    df = pd.DataFrame([dict(published_date=d, document_id="d3", title="新闻3标题", url="u3")])
                    return types.SimpleNamespace(iter_batches=lambda: iter([df[list(req.fields)]]))
                raise FakeErr("DATA_SERVICE_UNAVAILABLE", "temporary error")

        articles, meta = fetch_course_news(FakeNewsClient(), date(2026, 11, 10), date(2026, 11, 13))
        self.assertEqual([a["document_id"] for a in articles], ["d1", "d2", "d3"])
        self.assertEqual(articles[2]["content"], "")
        self.assertEqual(meta["body_degraded_dates"], ["2026-11-12"])
        self.assertEqual(meta["failed_dates"], ["2026-11-13"])
        self.assertFalse(meta["source_complete"])
        self.assertFalse(meta["body_complete"])
        self.assertIn("NEWS_BODY_SIZE_EXCEEDED_DEGRADED_TO_HEADLINES:2026-11-12", meta["issues"])
        self.assertIn("NEWS_DAY_UNAVAILABLE:2026-11-13:DATA_SERVICE_UNAVAILABLE", meta["issues"])

    def test_cross_day_market_feedback_from_school_bars_without_state(self):
        data = _add_v11_fixture_tables(FixtureData(6))
        prices, ref = build_news_price_inputs(
            data.frames["market.stock.daily_bars"],
            data.frames["market.stock.adjustment_factors"],
            data.frames["market.index.daily_bars"],
            data.sessions,
            AS_OF.date(),
            members=data.symbols,
        )
        cal = [d.isoformat() for d in data.sessions]
        ev = {
            "document_id": "d-fb", "symbol": "600005", "published_date": "2026-11-16",
            "event_type": "order", "stage": "disclosed", "direction": 1,
            "evidence_quote": "新签合同占营收15%", "relative_scale_available": True,
            "asset_scope": "company", "information_change": "first_seen",
            "company_role": "subject", "claim_status": "reported_fact",
        }
        scored = score_event(ev, cal, prices, ref, AS_OF.date().isoformat())
        # 发布于 11-16，截止 11-20 前已完整收盘 11-17、11-18、11-19 共 3 个交易日
        self.assertEqual(len(scored["market_feedback"]["observed_sessions"]), 3)
        self.assertNotEqual(scored["market_feedback"]["status"], "MISSING_PRICE")
        self.assertIsNotNone(scored["market_feedback"]["excess_return"])

    def test_long_window_risk_scan_catches_and_resolves_outside_short_window(self):
        # 25 个交易日前发布债务违约与终止上市公告，位于 10 日短窗口外
        secs = [{"symbol": "600001", "name": "甲公司"}, {"symbol": "600002", "name": "乙公司"}]
        long_df = pd.DataFrame([
            dict(
                published_date=date(2026, 10, 15), document_id="old-credit",
                title="甲公司发生债务违约公告", url="u1",
                content="甲公司公告称未能按期偿付本期债券本息，已发生债务违约。",
            ),
            dict(
                published_date=date(2026, 10, 16), document_id="old-listing",
                title="乙公司收到终止上市决定", url="u2",
                content="乙公司于昨日收到交易所终止上市决定，公司股票将被终止上市。",
            ),
            dict(
                published_date=date(2026, 10, 17), document_id="ordinary-old",
                title="甲公司召开业绩说明会", url="u3",
                content="无关普通公告",
            ),
        ])

        class FakeLongClient:
            def __init__(self):
                self.body_queries = 0

            def query(self, req):
                if "content" in req.fields:
                    self.body_queries += 1
                sub = long_df[(long_df["published_date"] >= req.start_date) & (long_df["published_date"] <= req.end_date)]
                return types.SimpleNamespace(iter_batches=lambda: iter([sub[list(req.fields)]]))

        client = FakeLongClient()
        arts, meta = fetch_long_window_risk_articles(client, date(2026, 10, 1), date(2026, 11, 5), secs)
        # 仅命中 10-15 和 10-16 两天补拉正文，10-17 普通公告绝不拉正文
        self.assertEqual(meta["candidate_risk_hits"], 2)
        self.assertEqual(client.body_queries, 2)
        long_events = extract_long_window_risk_events(arts, secs, "2026-11-20")
        pipe = run_news_pipeline(
            articles=[], securities=secs, as_of="2026-11-20",
            calendar=["2026-11-18", "2026-11-19", "2026-11-20"],
            prices={}, reference={}, eligible=["600001", "600002"], base_pool=["600001"],
            long_window_risk_events=long_events,
        )
        # 捕获未解除硬风险，且绝不污染常规短窗口 news_score 或生成事件候选
        self.assertEqual(pipe["risk_decisions"]["600001"]["action"], "NO_INCREASE")
        self.assertEqual(pipe["risk_decisions"]["600002"]["action"], "EXIT_WHEN_SELLABLE")
        self.assertEqual(pipe["stock_news"], [])
        self.assertEqual(pipe["candidate_decisions"]["selected"], [])

        # 新增确认解除公告后，甲公司旧违约风险被解除，乙公司仍保留 EXIT_WHEN_SELLABLE
        resolved_art = dict(
            published_date="2026-10-28", document_id="old-credit-resolved",
            title="甲公司债务已全额偿付违约事项已解除", url="u4",
            content="甲公司公告相关债券本息已全额偿付，违约事项已解除。",
        )
        long_events2 = extract_long_window_risk_events(arts + [resolved_art], secs, "2026-11-20")
        pipe2 = run_news_pipeline(
            articles=[], securities=secs, as_of="2026-11-20",
            calendar=["2026-11-18", "2026-11-19", "2026-11-20"],
            prices={}, reference={}, eligible=["600001", "600002"], base_pool=["600001"],
            long_window_risk_events=long_events2,
        )
        self.assertNotIn("600001", pipe2["risk_decisions"])
        self.assertEqual(pipe2["risk_decisions"]["600002"]["action"], "EXIT_WHEN_SELLABLE")

    def test_daily_exchange_carryover_skips_llm_reread_and_applies_fresh_feedback(self):
        ev = {
            "document_id": "d-carry", "symbol": "600001", "name": "示例股份",
            "published_date": "2026-11-18", "title": "示例股份签订重大合同占营收15%",
            "event_type": "order", "stage": "disclosed", "direction": 1,
            "evidence_quote": "示例股份签订重大合同占营收15%", "limitation_quote": "",
            "information_change": "first_seen", "related_document_ids": [],
            "risk_hint": False, "asset_scope": "company", "reason": "增厚收入",
            "body_available": True, "quotes_matched_input": True,
            "relative_scale_available": True, "company_role": "subject",
            "claim_status": "reported_fact", "opportunity_type": "sudden_positive",
            "novelty_basis": "fresh_disclosure", "incremental_fact": "重大合同",
            "opportunity_evidence_quote": "示例股份签订重大合同占营收15%",
            "impact_path": "earnings", "impact_horizon": "medium",
            "materiality": "medium", "materiality_basis_quote": "占营收15%",
        }
        payload = build_news_carryover_payload([ev], {}, "2026-11-19")
        payload["news_carryover_v1"]["external_blocked"] = ["600002"]
        payload["news_carryover_v1"]["manual_exit_symbols"] = ["600003"]
        payload["news_carryover_v1"]["manual_risk_caps"] = {"600004": 0.04}
        msg_md = "人工备忘\n```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```\n"
        parsed = parse_planning_news_carryover(msg_md, date(2026, 11, 20), eligible={"600001", "600002", "600003", "600004"})
        self.assertEqual(len(parsed["carried_events"]), 1)
        self.assertEqual(parsed["external_blocked"], ["600002"])
        self.assertEqual(parsed["manual_exit_symbols"], ["600003"])
        self.assertAlmostEqual(parsed["manual_risk_caps"]["600004"], 0.04)

        # 用接力事件运行管道：旧文档跳过 LLM 重调，但仍应用 11-19 最新真实行情超额反馈
        class CountingLLM:
            def __init__(self):
                self.calls = 0

            def generate_json(self, prompt, **kwargs):
                self.calls += 1
                return types.SimpleNamespace(content={"events": [], "reviewed_document_ids": [], "deferred_document_ids": []})

        llm = CountingLLM()
        pipe = run_news_pipeline(
            articles=[{"document_id": "d-carry", "published_date": "2026-11-18", "title": "示例股份签订重大合同占营收15%"}],
            securities=[{"symbol": "600001", "name": "示例股份"}],
            as_of="2026-11-20",
            calendar=["2026-11-18", "2026-11-19", "2026-11-20"],
            prices={("600001", "2026-11-19"): {"close": 10.5, "pre_close": 10.0}},
            reference={"2026-11-19": {"close": 100.0, "pre_close": 100.0}},
            eligible=["600001"], base_pool=[], llm=llm, available_seconds=800,
            carried_events=parsed["carried_events"],
        )
        self.assertEqual(llm.calls, 0)
        self.assertEqual(pipe["extraction"]["coverage"]["carried_over_skipped_documents"], 1)
        self.assertEqual(pipe["event_records"][0]["market_feedback"]["status"], "SUPPORTED")

        # 损坏/不受信任输入安全忽略不报错
        bad = parse_planning_news_carryover("```json\n{not valid json}\n```", date(2026, 11, 20))
        self.assertEqual(bad["carried_events"], [])
        self.assertIn("CARRYOVER_JSON_PARSE_ERROR", bad["issues"])

    def test_agent_prepare_daily_500_stock_full_phase1_and_sdk_limits(self):
        data = _add_v11_fixture_tables(FixtureData(500))
        ctx = types.SimpleNamespace(
            trading_date=AS_OF.date(),
            run_time=AS_OF,
            data_cutoff=AS_OF,
            data=data,
            llm=None,
        )
        plan1 = Agent().prepare_daily(ctx)
        plan2 = Agent().prepare_daily(ctx)
        self.assertIsInstance(plan1, Plan)
        self.assertEqual(plan1.status, "RESEARCH_READY")
        self.assertTrue(plan1.portfolio_ready)
        self.assertTrue(plan1.news_integrated)
        self.assertEqual(plan1.news_status, "NEWS_READY")
        self.assertEqual(plan1.weekly_anchor_date, "2026-11-16")
        self.assertFalse(plan1.is_weekly_rebalance_day)
        self.assertEqual(plan1.target_weights, {})

        # 周一（本周首个真实交易日）必须标记 is_weekly_rebalance_day=True
        monday = datetime(2026, 11, 16, 6, 30, tzinfo=BEIJING)
        ctx_mon = types.SimpleNamespace(
            trading_date=monday.date(),
            run_time=monday,
            data_cutoff=monday,
            data=data,
            llm=None,
        )
        plan_mon = Agent().prepare_daily(ctx_mon)
        self.assertEqual(plan_mon.weekly_anchor_date, "2026-11-16")
        self.assertTrue(plan_mon.is_weekly_rebalance_day)
        self.assertTrue(plan_mon.portfolio_ready)

        # 模拟平台 ZIP 根导入模式（无 package 上下文，验证 submission/ 内 5 文件自包含可运行）
        import importlib.util
        sub_dir = str(ROOT / "submission")
        added = sub_dir not in sys.path
        if added:
            sys.path.insert(0, sub_dir)
        try:
            spec = importlib.util.spec_from_file_location("agent_zip_root_check", ROOT / "submission/agent.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertTrue(hasattr(mod, "Agent"))
            self.assertIsNotNone(mod.Agent())
        finally:
            if added:
                sys.path.remove(sub_dir)
        self.assertEqual(plan1.eligible_count, 500)
        self.assertEqual(len(get_eligible(plan1)), 500)
        self.assertEqual(len(plan1.base_pool), 75)
        self.assertEqual(len(plan1.ranked_symbols), len(plan1.daily_research_universe))
        self.assertIn(plan1.market_regime, ("UP", "FLAT", "DOWN", "CRASH"))
        self.assertGreater(plan1.effective_budget, 0.0)
        all_scores = json.loads(plan1.all_scores_json)
        self.assertEqual(len(all_scores), 500)
        styles_map = json.loads(plan1.styles_by_symbol_json)
        self.assertEqual(len(styles_map), 500)

        # fresh_instance 严格确定性校验
        self.assertEqual(plan1.model_dump(), plan2.model_dump())

        # 严格线上 SDK PayloadLimits（单集合/映射 <= 256 项，单字符串 <= 512 KiB）
        limits = PayloadLimits(
            profile_id="course-v11",
            profile_version="1",
            max_plan_bytes=10_000_000,
            max_state_bytes=10_000_000,
            max_nesting_depth=16,
            max_collection_items=256,
            max_mapping_items=256,
            max_string_bytes=512 * 1024,
        )
        encoded = encode_payload(plan1, limits=limits)
        self.assertLess(encoded.payload_size_bytes, 250_000)
        frozen, _ = readonly_plan_view(plan1, limits=limits)
        with self.assertRaises(Exception):
            frozen.status = "MUTATED"

        fb = feedback_text(plan1).encode("utf-8")
        self.assertLessEqual(len(fb), 65536)


if __name__ == "__main__":
    unittest.main()
