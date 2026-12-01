"""A12 V11 组合约束与聚宽单文件策略验证。平台接口由合成数据模拟，无线上成交。"""
import ast
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_joinquant_portfolio import DEST, build
from submission.portfolio import (
    CATEGORY_CAP,
    MARKET_BUDGET,
    STOCK_CAP,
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
        # 5日跌幅在 [-10%, -8%] 且收盘低于 MA60 -> CRASH；高于 MA60 -> FLAT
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
        # 修复 BUDGET_TOPUP 漏洞后，命中 no_increase 的 a 绝不能被顶仓超过 0.03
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

    def test_industry_cap_and_course_empty_industry_fallback(self):
        names = list("abcdefghijklmnop")
        scores = {s: -i for i, s in enumerate(names)}
        cats = dict.fromkeys(names, "STANDARD")
        inds = {s: "I" if i < 7 else s for i, s in enumerate(names)}
        w, _ = build_targets("UP", scores, names, names, cats, inds, {}, {}, names)
        self.assertLessEqual(sum(w.get(s, 0.0) for s in names[:7]), 0.30 + 1e-9)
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

    def test_generated_joinquant_strategy_sync_and_syntax(self):
        code = build()
        self.assertTrue(DEST.is_file())
        self.assertEqual(code, DEST.read_text(encoding="utf-8"))
        ast.parse(code)
        self.assertIn("per_stock_cap = min(stock_cap, risk_caps.get(s, stock_cap))", code)


if __name__ == "__main__":
    unittest.main()
