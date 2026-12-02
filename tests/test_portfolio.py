"""A12 V11 组合约束与方案 B（日频限额平滑调仓）单元测试。全部为合成数据，无线上成交。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from submission.portfolio import (
    CATEGORY_CAP,
    DAILY_MAX_NEW_ENTRIES,
    DAILY_MIN_SCORE_MARGIN,
    MARKET_BUDGET,
    STOCK_CAP,
    build_daily_capped_targets,
    build_targets,
    continuous_budget,
    market_regime,
    resolve_market_state,
)


class PortfolioTest(unittest.TestCase):
    def test_regimes_and_shock_rules(self):
        days = pd.bdate_range("2020-01-01", periods=70)
        for ret, result in [(0.003, "UP"), (0.0001, "FLAT"), (-0.003, "DOWN")]:
            close = pd.Series((1 + ret) ** np.arange(70), index=days)
            self.assertEqual(market_regime(close, days[62]), result)
        # 5日跌幅 <= -10% 直接 CRASH
        close = pd.Series(100.0, index=days)
        close.iloc[63] = 89.0
        self.assertEqual(market_regime(close, days[62]), "CRASH")
        # 5日跌幅在 [-10%, -8%] 且收盘低于 MA60 -> CRASH
        close2 = pd.Series(100.0, index=days)
        close2.iloc[62] = 91.5
        self.assertEqual(market_regime(close2, days[62]), "CRASH")
        # 缺值返回 None
        close.iloc[58] = np.nan
        self.assertIsNone(market_regime(close, days[62]))

    def test_caps_skip_candidates_and_locked_slot(self):
        names = list("abcdefghijklmnop")
        scores = {s: -i for i, s in enumerate(names)}
        cats = {s: "DEFENSIVE" if i < 5 else "STANDARD" for i, s in enumerate(names)}
        inds = {s: s for s in names}
        for regime in MARKET_BUDGET:
            weights, _ = build_targets(
                regime, scores, names, names, cats, inds, {"x": 0.12}, {"x": 0.12}, names,
            )
            self.assertAlmostEqual(weights["x"], 0.12)
            self.assertLessEqual(sum(w > 0 for w in weights.values()), 10)
            self.assertLessEqual(sum(weights.values()), MARKET_BUDGET[regime] + 1e-10)
            self.assertLessEqual(
                sum(weights.get(s, 0.0) for s in names[:5]) + 0.12,
                CATEGORY_CAP[regime]["DEFENSIVE"] + 1e-10,
            )

    def test_hold_missing_exit_nonmember_and_news_constraints(self):
        names = list("abc")
        weights, _ = build_targets(
            "UP",
            {"a": 3, "b": 2},
            names,
            names,
            {"a": "STANDARD", "b": "STANDARD"},
            {"a": "i", "b": "j", "c": "i"},
            {"a": 0.03, "c": 0.06, "x": 0.07},
            {"x": 0.02},
            names,
            risk_caps={"a": 0.05, "b": 0.0},
            no_increase={"a"},
        )
        self.assertAlmostEqual(weights["a"], 0.03)
        self.assertAlmostEqual(weights["c"], 0.06)
        self.assertAlmostEqual(weights["x"], 0.02)
        self.assertAlmostEqual(weights.get("b", 0.0), 0.0)

    def test_topup_respects_risk_cap_and_no_increase(self):
        names = list("abcd")
        scores = {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0}
        cats = dict.fromkeys(names, "STANDARD")
        inds = {s: s for s in names}
        weights, _ = build_targets(
            "UP",
            scores,
            names,
            names,
            cats,
            inds,
            {"a": 0.03, "b": 0.02},
            {},
            names,
            risk_caps={"a": 0.05, "b": 0.04},
            no_increase={"a"},
            budget=0.90,
        )
        self.assertAlmostEqual(weights["a"], 0.03)
        self.assertAlmostEqual(weights["b"], 0.04)
        self.assertAlmostEqual(weights["c"], STOCK_CAP)
        self.assertAlmostEqual(weights["d"], STOCK_CAP)

    def test_course_empty_industry_fallback(self):
        names = list("abcdefghijklmnop")
        scores = {s: -i for i, s in enumerate(names)}
        cats = dict.fromkeys(names, "STANDARD")
        # 课程平台无申万个股映射（industries={}）时不能锁死全部买入
        w_course, _ = build_targets("UP", scores, names, names, cats, {}, {}, {}, names)
        self.assertAlmostEqual(sum(w_course.values()), MARKET_BUDGET["UP"], places=4)

    def test_continuous_budget_and_stateless_market_state(self):
        days = list(pd.bdate_range("2025-01-01", periods=95).date)
        closes = pd.Series(100.0 * (1.0015 ** np.arange(len(days))), index=days)
        b = continuous_budget(closes, days[-1], "UP")
        self.assertIsNotNone(b)
        self.assertGreaterEqual(b, 0.40)
        self.assertLessEqual(b, 1.0)
        state = resolve_market_state(closes, days[-1])
        self.assertEqual(state["status"], "READY")
        self.assertIn(state["regime"], ("UP", "FLAT", "DOWN", "CRASH"))
        self.assertGreater(state["effective_budget"], 0.0)

    def test_planb_daily_capped_limits_new_entries_and_enforces_score_margin(self):
        # 35 只候选股：前 10 只分数 0.90~0.81，第 26~35 只（当前持仓，已跌出 KEEP_RANK=25）分数 0.50~0.41
        syms = [f"600{i:03d}" for i in range(1, 36)]
        scores = {s: round(0.90 - idx * 0.015, 4) for idx, s in enumerate(syms)}
        cats = dict.fromkeys(syms, "STANDARD")
        held = {s: 0.08 for s in syms[25:35]}

        targets, _, approved = build_daily_capped_targets(
            regime="UP",
            scores=scores,
            universe=syms,
            research=syms,
            styles=cats,
            current=held,
            locked={},
            can_buy=syms,
            budget=0.80,
        )
        # 正常持仓日最多新进 DAILY_MAX_NEW_ENTRIES=2 只，其余 8 只老仓今日继续保留
        self.assertEqual(len(approved), DAILY_MAX_NEW_ENTRIES)
        new_names = [s for s, w in targets.items() if w > 1e-6 and s not in held]
        self.assertEqual(len(new_names), DAILY_MAX_NEW_ENTRIES)
        self.assertEqual(len([s for s, w in targets.items() if w > 1e-6]), 10)

        # 若新股仅比老股高 0.02（< DAILY_MIN_SCORE_MARGIN=0.05）且老股无负面新闻 -> 不替换
        tight_scores = {s: 0.70 for s in syms}
        for idx, s in enumerate(syms[:25]):
            tight_scores[s] = 0.72 - idx * 0.0005
        for idx, s in enumerate(syms[25:35]):
            tight_scores[s] = 0.70 - idx * 0.0005  # 最大分差仅 0.0245 < 0.05
        targets_hold, _, approved_none = build_daily_capped_targets(
            regime="UP",
            scores=tight_scores,
            universe=syms,
            research=syms,
            styles=cats,
            current=held,
            locked={},
            can_buy=syms,
            budget=0.80,
        )
        self.assertEqual(approved_none, [])
        self.assertEqual(set(s for s, w in targets_hold.items() if w > 1e-6), set(held))

        # 若最弱老仓携带负面新闻（news_score < 0），免除最小分差门槛，允许替换
        weakest_old = syms[34]
        targets_neg, _, approved_neg = build_daily_capped_targets(
            regime="UP",
            scores=tight_scores,
            universe=syms,
            research=syms,
            styles=cats,
            current=held,
            locked={},
            can_buy=syms,
            news_scores={weakest_old: -0.4},
            budget=0.80,
        )
        self.assertEqual(len(approved_neg), 1)
        self.assertLessEqual(targets_neg.get(weakest_old, 0.0), 1e-6)
        self.assertGreater(DAILY_MIN_SCORE_MARGIN, 0.0)


if __name__ == "__main__":
    unittest.main()
