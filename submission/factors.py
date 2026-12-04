# -*- coding: utf-8 -*-
"""V11 多因子模块（按 A12 2018-2026 中证500 102期 IC 检验口径拆分并适配课程 SDK）。

核心约定：
1. 因子横截面分位一律在 eligible（当前中证500有效成分）全域计算，确保截面口径一致；
2. 行业中性化在提供申万一级映射时生效（普通因子 1.00，流动性三因子 low_vol/amt_cv/rel_amt 0.20）；
   课程平台 sw_industry_classify 无个股映射时自动退化为全池截面分位，并在覆盖报告中显式标注；
3. CSMAR 财报严格使用合并 A 表、DeclareDate 防前视与累计季报转 TTM，绝不按季末或法定截止日回填；
4. 缺因子不悄然补 0 或 0.5，默认按该股有效因子权重重新归一化并逐股记录 missing_factors；
5. 提供与新闻分 [-1, 1] 合成的接口，明确拒绝旧百分制新闻分。
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import math
import time as clock_time

import numpy as np
import pandas as pd

try:
    from arena_sdk.data import DataRequest
    from arena_sdk.errors import DataClientError
except ImportError:  # 允许无 SDK 的离线纯函数环境导入
    DataRequest = None
    DataClientError = Exception


BEIJING = timezone(timedelta(hours=8))

# ======================================================================
# 一、A12 V11 因子参数（单一来源）
# ======================================================================

FACTOR_VERSION = "v12-plane-value-intrarev"

IND_WEIGHT = 1.00
IND_WEIGHT_LIQ = 0.20
IND_MIN_MEMBERS = 4

ENABLE_UP_ATTACK = True
LIQ_STYLE_FACTORS = frozenset({"low_vol", "amt_cv", "rel_amt"})
ACTIVE_FACTORS = (
    "low_vol", "amt_cv", "rev_20", "rel_amt",
    "roe", "cfoa", "ep_ttm", "intraday_rev_20", "mom_60_skip5",
)

# Plan E（聚宽 4 年实测 +28.68% / 超额 +23.74% / 夏普 0.208 / 645 笔低摩擦）四态因子权重：
# 全周期保持 low_vol(20%~35%) 抗跌压舱石，补齐盈利估值 ep_ttm 与震荡市日内洗盘反转 intraday_rev_20。
UP_ATTACK_WEIGHTS: dict[str, float] = {
    "mom_60_skip5": 0.15,
    "intraday_rev_20": 0.15,
    "rev_20": 0.00,
    "low_vol": 0.20,
    "amt_cv": 0.15,
    "rel_amt": 0.00,
    "ep_ttm": 0.15,
    "roe": 0.10,
    "cfoa": 0.10,
    "growth": 0.00,
    "low_lev": 0.00,
    "flow": 0.00,
    "flow_stab": 0.00,
}

REGIME_FACTOR_WEIGHTS: dict[str, dict[str, float]] = {
    "UP": dict(UP_ATTACK_WEIGHTS),
    "FLAT": {
        "mom_60_skip5": 0.00, "intraday_rev_20": 0.15, "rev_20": 0.15,
        "low_vol": 0.25, "amt_cv": 0.15, "rel_amt": 0.00,
        "ep_ttm": 0.15, "roe": 0.10, "cfoa": 0.05,
        "growth": 0.00, "low_lev": 0.00, "flow": 0.00, "flow_stab": 0.00,
    },
    "DOWN": {
        "mom_60_skip5": 0.00, "intraday_rev_20": 0.00, "rev_20": 0.20,
        "low_vol": 0.30, "amt_cv": 0.15, "rel_amt": 0.15,
        "ep_ttm": 0.10, "roe": 0.05, "cfoa": 0.05,
        "growth": 0.00, "low_lev": 0.00, "flow": 0.00, "flow_stab": 0.00,
    },
    "CRASH": {
        "mom_60_skip5": 0.00, "intraday_rev_20": 0.00, "rev_20": 0.15,
        "low_vol": 0.35, "amt_cv": 0.15, "rel_amt": 0.15,
        "ep_ttm": 0.10, "roe": 0.05, "cfoa": 0.05,
        "growth": 0.00, "low_lev": 0.00, "flow": 0.00, "flow_stab": 0.00,
    },
}

# 课程平台 CSMAR 财报资源及已核对字段（1203 数据字典已核验 A003101000 为实收资本/总股本）
BALANCE_RESOURCE = "fundamental.csmar.balance_sheet"
INCOME_RESOURCE = "fundamental.csmar.income_statement"
CASHFLOW_RESOURCE = "fundamental.csmar.cash_flow"

BALANCE_FIELDS = (
    "Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect",
    "A001000000",  # 资产总计
    "A002000000",  # 负债合计
    "A003000000",  # 所有者权益合计
    "A003100000",  # 归属于母公司所有者权益合计
    "A003101000",  # 实收资本（或股本，用于按 raw_close 估算总市值及 EP_TTM）
)
INCOME_FIELDS = (
    "Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect",
    "B001100000",  # 营业总收入（年内累计）
    "B002000101",  # 归属于母公司所有者的净利润（年内累计）
)
CASHFLOW_FIELDS = (
    "Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect",
    "C001000000",  # 经营活动产生的现金流量净额（年内累计）
)


# ======================================================================
# 二、通用数值与行业中性化分位工具（无全局可变状态）
# ======================================================================

def number(value) -> float | None:
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def percentiles(values: dict[str, float]) -> dict[str, float]:
    """中位秩分位：(平均名次 - 0.5) / N；并列同分。"""
    valid = {s: number(v) for s, v in values.items() if number(v) is not None}
    if not valid:
        return {}
    series = pd.Series(valid, dtype=float)
    return ((series.rank(method="average") - 0.5) / len(series)).to_dict()


def hybrid_industry_percentiles(
    values: dict[str, float],
    industries: dict[str, str | None] | None = None,
    ind_weight: float = IND_WEIGHT,
    min_members: int = IND_MIN_MEMBERS,
) -> tuple[dict[str, float], dict[str, object]]:
    """行业内分位与全池分位的混合中性化；无行业映射时安全退化为全池分位。"""
    global_pct = percentiles(values)
    if not global_pct:
        return {}, {
            "domain_count": 0,
            "industry_groups": 0,
            "neutralized_count": 0,
            "neutralization_applied": False,
            "reason": "EMPTY_FACTOR_VALUES",
        }
    industries = industries or {}
    groups: dict[str, dict[str, float]] = {}
    for s, v in values.items():
        if s in global_pct:
            ind = industries.get(s)
            if ind:
                groups.setdefault(str(ind), {})[s] = v
    ind_pct: dict[str, float] = {}
    for sub in groups.values():
        if len(sub) >= min_members:
            ind_pct.update(percentiles(sub))
    out: dict[str, float] = {}
    for s, gp in global_pct.items():
        if s in ind_pct:
            out[s] = (1.0 - ind_weight) * gp + ind_weight * ind_pct[s]
        else:
            out[s] = gp
    applied = bool(ind_pct)
    reason = "OK" if applied else (
        "INDUSTRY_MAPPING_UNAVAILABLE" if not groups else "INDUSTRY_GROUP_TOO_SMALL"
    )
    coverage = {
        "domain_count": len(out),
        "industry_groups": len(groups),
        "neutralized_count": len(ind_pct),
        "neutralization_applied": applied,
        "reason": reason,
    }
    return out, coverage


# ======================================================================
# 三、价格复权面板与资金流特征构造（适配学校 DataFrame）
# ======================================================================

def build_adjusted_panels(
    bars: pd.DataFrame,
    adjustments: pd.DataFrame,
    members: list[str] | tuple[str, ...],
    days: list[date],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按交易日历构造因果前向填充复权后的 (close_mat, high_mat, amt_mat)。

    绝不使用 bfill，也不将缺口压缩；无 high 列时以 close 兜底。
    """
    members_list = list(members)
    if bars is None or bars.empty or not members_list or not days:
        empty = pd.DataFrame(index=days, columns=members_list, dtype=float)
        return empty, empty.copy(), empty.copy()

    b = bars.copy()
    b["trading_date"] = pd.to_datetime(b["trading_date"]).dt.date
    b = b[b["trading_date"] <= days[-1]].drop_duplicates(subset=["symbol", "trading_date"])

    def _pivot(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        if col not in frame.columns:
            return pd.DataFrame(index=days, columns=members_list, dtype=float)
        p = frame.pivot(index="trading_date", columns="symbol", values=col)
        return p.apply(pd.to_numeric, errors="coerce").reindex(index=days, columns=members_list)

    close_raw = _pivot(b, "close")
    high_raw = _pivot(b, "high") if "high" in b.columns else close_raw.copy()
    amt_mat = _pivot(b, "amount")

    if adjustments is not None and not adjustments.empty:
        adj = adjustments.copy()
        adj["trading_date"] = pd.to_datetime(adj["trading_date"]).dt.date
        adj = adj[adj["trading_date"] <= days[-1]].drop_duplicates(subset=["symbol", "trading_date"])
        adj_p = adj.pivot(index="trading_date", columns="symbol", values="adjustment_factor")
        adj_p = adj_p.apply(pd.to_numeric, errors="coerce").reindex(columns=members_list)
        present = adj.assign(_p=True).pivot(index="trading_date", columns="symbol", values="_p")
        present = present.reindex(index=adj_p.index, columns=members_list).eq(True)
        invalid = present & ((adj_p <= 0) | ~np.isfinite(adj_p))
        adj_p = adj_p.mask(invalid, 0.0)
        union_days = sorted(set(days) | set(adj_p.index))
        adj_aligned = adj_p.reindex(union_days).ffill().reindex(days)
    else:
        adj_aligned = pd.DataFrame(1.0, index=days, columns=members_list)

    valid_adj = np.isfinite(adj_aligned) & (adj_aligned > 0)
    close_mat = (close_raw * adj_aligned).where(np.isfinite(close_raw) & (close_raw > 0) & valid_adj)
    high_mat = (high_raw * adj_aligned).where(np.isfinite(high_raw) & (high_raw > 0) & valid_adj)
    high_mat = high_mat.fillna(close_mat)
    return close_mat, high_mat, amt_mat


def build_adjusted_open_panel(
    bars: pd.DataFrame | None,
    adjustments: pd.DataFrame | None,
    members: list[str] | tuple[str, ...],
    days: list[date],
) -> pd.DataFrame:
    """按与 build_adjusted_panels 相同因果复权口径构造 open_mat（供日内反转 intraday_rev_20 使用）。"""
    members_list = list(members)
    if bars is None or bars.empty or not members_list or not days or "open" not in bars.columns:
        return pd.DataFrame(index=days, columns=members_list, dtype=float)
    b = bars.copy()
    b["trading_date"] = pd.to_datetime(b["trading_date"]).dt.date
    b = b[b["trading_date"] <= days[-1]].drop_duplicates(subset=["symbol", "trading_date"])
    open_raw = b.pivot(index="trading_date", columns="symbol", values="open")
    open_raw = open_raw.apply(pd.to_numeric, errors="coerce").reindex(index=days, columns=members_list)
    if adjustments is not None and not adjustments.empty:
        adj = adjustments.copy()
        adj["trading_date"] = pd.to_datetime(adj["trading_date"]).dt.date
        adj = adj[adj["trading_date"] <= days[-1]].drop_duplicates(subset=["symbol", "trading_date"])
        adj_p = adj.pivot(index="trading_date", columns="symbol", values="adjustment_factor")
        adj_p = adj_p.apply(pd.to_numeric, errors="coerce").reindex(columns=members_list)
        present = adj.assign(_p=True).pivot(index="trading_date", columns="symbol", values="_p")
        present = present.reindex(index=adj_p.index, columns=members_list).eq(True)
        invalid = present & ((adj_p <= 0) | ~np.isfinite(adj_p))
        adj_p = adj_p.mask(invalid, 0.0)
        union_days = sorted(set(days) | set(adj_p.index))
        adj_aligned = adj_p.reindex(union_days).ffill().reindex(days)
    else:
        adj_aligned = pd.DataFrame(1.0, index=days, columns=members_list)
    valid_adj = np.isfinite(adj_aligned) & (adj_aligned > 0)
    return (open_raw * adj_aligned).where(np.isfinite(open_raw) & (open_raw > 0) & valid_adj)


def compute_moneyflow_factors(
    moneyflow: pd.DataFrame | None,
    amt_mat: pd.DataFrame,
    eligible: list[str] | tuple[str, ...],
    *,
    flow_days: int = 20,
    flow_unit_scale: float = 10000.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """从学校 market.stock.moneyflow_daily 计算 20 日资金流强度与大单稳定性。"""
    total_ratio: dict[str, float] = {}
    flow_stability: dict[str, float] = {}
    if moneyflow is None or moneyflow.empty or amt_mat is None or amt_mat.empty:
        return total_ratio, flow_stability

    mf = moneyflow.copy()
    mf["trading_date"] = pd.to_datetime(mf["trading_date"]).dt.date
    window_days = list(amt_mat.index[-flow_days:])
    if not window_days:
        return total_ratio, flow_stability
    mf = mf[mf["trading_date"].isin(window_days)].drop_duplicates(subset=["symbol", "trading_date"])
    if mf.empty:
        return total_ratio, flow_stability

    amt_sum_20 = amt_mat.iloc[-flow_days:].sum(min_count=1).to_dict()
    has_big = {"buy_elg_amount", "sell_elg_amount", "buy_lg_amount", "sell_lg_amount"}.issubset(mf.columns)
    if has_big:
        for col in ("buy_elg_amount", "sell_elg_amount", "buy_lg_amount", "sell_lg_amount"):
            mf[col] = pd.to_numeric(mf[col], errors="coerce")
        mf["big_net"] = (
            (mf["buy_elg_amount"] - mf["sell_elg_amount"])
            + (mf["buy_lg_amount"] - mf["sell_lg_amount"])
        )
    if "net_mf_amount" in mf.columns:
        mf["net_mf_amount"] = pd.to_numeric(mf["net_mf_amount"], errors="coerce")

    grouped = {sym: grp for sym, grp in mf.groupby("symbol")}
    for s in eligible:
        amt = number(amt_sum_20.get(s))
        grp = grouped.get(s)
        if amt is None or amt <= 0 or grp is None or len(grp) < flow_days:
            continue
        if "net_mf_amount" in grp.columns and grp["net_mf_amount"].notna().all():
            total_ratio[s] = float(grp["net_mf_amount"].sum()) * flow_unit_scale / amt
        if has_big and grp["big_net"].notna().all():
            big_ratio = float(grp["big_net"].sum()) * flow_unit_scale / amt
            pos_days = float((grp["big_net"] > 0).mean())
            flow_stability[s] = (
                0.60 * float(np.clip(big_ratio, -0.15, 0.15)) / 0.15
                + 0.40 * (pos_days - 0.5)
            )
    return total_ratio, flow_stability


# ======================================================================
# 四、CSMAR 三表合规防前视基本面计算（TTM + 归母口径）
# ======================================================================

def _available_at(value) -> datetime | None:
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    text = str(value).strip()
    try:
        stamp = pd.Timestamp(text)
        if len(text) == 10:
            # 仅含公告日时保守按次日零点生效，避免假定盘前已披露。
            return datetime.combine(stamp.date() + timedelta(days=1), time(), BEIJING)
        return stamp.to_pydatetime().replace(tzinfo=BEIJING) if stamp.tzinfo is None else stamp.to_pydatetime()
    except (ValueError, TypeError):
        return None


def _is_corrected(value) -> bool:
    flag = str(value or "").strip().lower()
    return flag not in ("", "none", "nan", "<na>", "0", "0.0", "n", "false", "否")


def _index_csmar_reports(
    frame: pd.DataFrame | None,
    eligible_set: set[str],
    as_of: datetime,
    value_fields: tuple[str, ...],
    first_observed_at: datetime | None = None,
) -> tuple[dict[str, dict[date, dict]], dict[str, list[str]]]:
    records: dict[str, dict[date, dict]] = {s: {} for s in eligible_set}
    problems: dict[str, list[str]] = {s: [] for s in eligible_set}
    if frame is None or frame.empty:
        return records, problems
    for row in frame.to_dict("records"):
        raw_code = str(row.get("Stkcd", "")).strip()
        stock = raw_code.zfill(6) if raw_code.isdigit() and len(raw_code) <= 6 else raw_code
        if stock not in records or str(row.get("Typrep", "")).strip() != "A":
            continue
        try:
            period = pd.Timestamp(row["Accper"]).date()
        except (ValueError, TypeError, KeyError):
            problems[stock].append("REPORT_PERIOD_INVALID")
            continue
        if (period.month, period.day) not in ((3, 31), (6, 30), (9, 30), (12, 31)) or period >= as_of.date():
            continue
        avail = _available_at(row.get("DeclareDate"))
        corrected = _is_corrected(row.get("IfCorrect"))
        if corrected or avail is None:
            if first_observed_at is None:
                problems[stock].append(f"REPORT_AVAILABLE_AT_MISSING:{period.isoformat()}")
                continue
            avail = max(avail, first_observed_at) if avail else first_observed_at
        if avail > as_of:
            continue
        if period in records[stock]:
            old = records[stock][period]
            same = all(number(old.get(f)) == number(row.get(f)) for f in value_fields)
            if not same:
                problems[stock].append(f"REPORT_VERSION_CONFLICT:{period.isoformat()}")
                continue
        records[stock][period] = row
    return records, problems


def _ttm_value(reports: dict[date, dict], period: date, field: str) -> float | None:
    if period.month == 12:
        row = reports.get(period)
        return number(row.get(field)) if row is not None else None
    cur = reports.get(period)
    prev_annual = reports.get(date(period.year - 1, 12, 31))
    prev_same = reports.get(date(period.year - 1, period.month, period.day))
    if cur is None or prev_annual is None or prev_same is None:
        return None
    v_cur, v_ann, v_prev = number(cur.get(field)), number(prev_annual.get(field)), number(prev_same.get(field))
    if v_cur is None or v_ann is None or v_prev is None:
        return None
    return v_cur + v_ann - v_prev


def build_csmar_fundamentals(
    balance_df: pd.DataFrame | None,
    income_df: pd.DataFrame | None,
    cashflow_df: pd.DataFrame | None,
    eligible: list[str] | tuple[str, ...],
    as_of: datetime,
    *,
    first_observed_at: datetime | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """从 CSMAR 合并 A 表构造与 A12 对齐的 roe_clean / cfoa / low_lev / growth。

    严格遵守防前视与累计转 TTM 口径；缺失时保留 NaN，不回填季末也不填 0。
    """
    if as_of.tzinfo is None or (first_observed_at is not None and first_observed_at.tzinfo is None):
        raise ValueError("财务截止点与首次采集时间必须带时区")
    as_of_bj = as_of.astimezone(BEIJING)
    obs_bj = first_observed_at.astimezone(BEIJING) if first_observed_at is not None else None
    eligible_list = list(eligible)
    eligible_set = set(eligible_list)

    bal_rec, bal_err = _index_csmar_reports(
        balance_df, eligible_set, as_of_bj, ("A001000000", "A002000000", "A003100000", "A003101000"), obs_bj,
    )
    inc_rec, inc_err = _index_csmar_reports(
        income_df, eligible_set, as_of_bj, ("B001100000", "B002000101"), obs_bj,
    )
    cf_rec, cf_err = _index_csmar_reports(
        cashflow_df, eligible_set, as_of_bj, ("C001000000",), obs_bj,
    )

    rows = []
    issues: dict[str, list[str]] = {}
    for s in eligible_list:
        errs = sorted(set(bal_err.get(s, []) + inc_err.get(s, []) + cf_err.get(s, [])))
        has_conflict = any("REPORT_VERSION_CONFLICT" in e for e in errs)
        roe_val = np.nan
        cfoa_val = np.nan
        low_lev_val = np.nan
        growth_val = np.nan
        np_ttm_val = np.nan
        paid_in_cap_val = np.nan

        if not has_conflict:
            bal_periods = bal_rec.get(s, {})
            inc_periods = inc_rec.get(s, {})
            cf_periods = cf_rec.get(s, {})

            ta = tl = eq_parent = None
            if bal_periods:
                bp = max(bal_periods)
                brow = bal_periods[bp]
                ta = number(brow.get("A001000000"))
                tl = number(brow.get("A002000000"))
                eq_parent = number(brow.get("A003100000"))
                if eq_parent is None:
                    eq_parent = number(brow.get("A003000000"))
                pic = number(brow.get("A003101000"))
                if pic is not None and pic > 0:
                    paid_in_cap_val = float(pic)
                if ta is not None and ta > 0 and tl is not None:
                    low_lev_val = -float(np.clip(tl / ta, 0.0, 1.20))

            if inc_periods:
                ip = max(inc_periods)
                np_ttm = _ttm_value(inc_periods, ip, "B002000101")
                rev_ttm = _ttm_value(inc_periods, ip, "B001100000")
                if np_ttm is not None:
                    np_ttm_val = float(np_ttm)
                if np_ttm is not None and eq_parent is not None and eq_parent > 0:
                    # 乘 100 对齐聚宽 indicator.roe 百分数口径（如 15.0 表示 15%）
                    roe_val = float(np.clip((np_ttm / eq_parent) * 100.0, -50.0, 60.0))
                prior_p = date(ip.year - 1, ip.month, ip.day)
                np_prev = _ttm_value(inc_periods, prior_p, "B002000101")
                rev_prev = _ttm_value(inc_periods, prior_p, "B001100000")
                p_g = (
                    float(np.clip((np_ttm - np_prev) / abs(np_prev) * 100.0, -100.0, 200.0))
                    if np_ttm is not None and np_prev is not None and abs(np_prev) > 1e-6 else np.nan
                )
                r_g = (
                    float(np.clip((rev_ttm - rev_prev) / abs(rev_prev) * 100.0, -80.0, 150.0))
                    if rev_ttm is not None and rev_prev is not None and abs(rev_prev) > 1e-6 else np.nan
                )
                if not (math.isnan(p_g) and math.isnan(r_g)):
                    growth_val = 0.55 * (0.0 if math.isnan(p_g) else p_g) + 0.45 * (0.0 if math.isnan(r_g) else r_g)

            if cf_periods and ta is not None and ta > 0:
                cp = max(cf_periods)
                ocf_ttm = _ttm_value(cf_periods, cp, "C001000000")
                if ocf_ttm is not None:
                    cfoa_val = float(np.clip(ocf_ttm / ta, -0.30, 0.30))

        rows.append({
            "symbol": s,
            "roe_clean": roe_val,
            "cfoa": cfoa_val,
            "low_lev": low_lev_val,
            "growth": growth_val,
            "net_profit_ttm": np_ttm_val,
            "paid_in_capital": paid_in_cap_val,
        })
        if errs:
            issues[s] = errs

    fdf = pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame(
        columns=["roe_clean", "cfoa", "low_lev", "growth", "net_profit_ttm", "paid_in_capital"]
    )
    return fdf, issues


def fetch_csmar_fundamentals(
    client,
    eligible: list[str] | tuple[str, ...],
    as_of: datetime,
    *,
    lookback_years: int = 3,
    first_observed_at: datetime | None = None,
    budget_seconds: float = 120.0,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """通过课程 SDK 查询 CSMAR 三表并构造防前视基本面；任何表失败均单表降级。"""
    data_issues: list[str] = []
    if client is None or DataRequest is None:
        return pd.DataFrame(index=list(eligible), columns=["roe_clean", "cfoa", "low_lev", "growth"]), {}, [
            "CSMAR_CLIENT_UNAVAILABLE"
        ]
    deadline = clock_time.monotonic() + budget_seconds
    end_day = as_of.astimezone(BEIJING).date()
    start_year = end_day.year - lookback_years
    quarters: list[date] = []
    for y in range(start_year, end_day.year + 1):
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            q = date(y, m, d)
            if q < end_day:
                quarters.append(q)

    def _load(resource: str, fields: tuple[str, ...]) -> pd.DataFrame:
        frames = []
        for q in quarters:
            if clock_time.monotonic() >= deadline:
                data_issues.append(f"{resource}:TIME_BUDGET_EXHAUSTED")
                break
            try:
                res = client.query(DataRequest(
                    resource_id=resource,
                    fields=fields,
                    start_date=q,
                    end_date=q,
                ))
                parts = list(res.iter_batches()) if hasattr(res, "iter_batches") else [res.read_all()]
                for p in parts:
                    if p is not None and not p.empty:
                        frames.append(p)
            except DataClientError as exc:
                code = getattr(getattr(exc, "error_info", None), "code", "DATA_CLIENT_ERROR")
                if code == "DATA_NOT_AVAILABLE":
                    continue
                data_issues.append(f"{resource}:{code}:{q.isoformat()}")
                break
            except Exception as exc:
                data_issues.append(f"{resource}:QUERY_FAILED:{type(exc).__name__}")
                break
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=fields)

    bal = _load(BALANCE_RESOURCE, BALANCE_FIELDS)
    inc = _load(INCOME_RESOURCE, INCOME_FIELDS)
    cf = _load(CASHFLOW_RESOURCE, CASHFLOW_FIELDS)
    fdf, stock_issues = build_csmar_fundamentals(
        bal, inc, cf, eligible, as_of, first_observed_at=first_observed_at,
    )
    return fdf, stock_issues, data_issues


# ======================================================================
# 五、V11 原始因子计算、全域排名与分状态综合评分
# ======================================================================

def compute_raw_factors(
    close_mat: pd.DataFrame,
    amt_mat: pd.DataFrame,
    eligible: list[str] | tuple[str, ...],
    *,
    fundamentals: pd.DataFrame | None = None,
    open_mat: pd.DataFrame | None = None,
    raw_closes: dict[str, float] | None = None,
    flow_ratio: dict[str, float] | None = None,
    flow_stab: dict[str, float] | None = None,
    vol_days: int = 60,
    annual_sessions: int = 252,
) -> dict[str, dict[str, float]]:
    """在 eligible 全域计算 Plan E 多因子原始值（方向已统一为越大越好）。"""
    flow_ratio = flow_ratio or {}
    flow_stab = flow_stab or {}
    raw_closes = raw_closes or {}
    raw: dict[str, dict[str, float]] = {
        "mom_60_skip5": {},
        "intraday_rev_20": {},
        "rev_20": {},
        "low_vol": {},
        "ep_ttm": {},
        "roe": {},
        "cfoa": {},
        "growth": {},
        "low_lev": {},
        "flow": {},
        "flow_stab": {},
        "amt_cv": {},
        "rel_amt": {},
    }
    if close_mat is None or close_mat.empty:
        return raw

    ret_window = close_mat.iloc[-(vol_days + 1):]
    ret_mat_60 = (ret_window / ret_window.shift(1) - 1.0).iloc[1:]

    for s in eligible:
        if s in close_mat.columns:
            px = close_mat[s]
            amt = amt_mat[s] if (amt_mat is not None and s in amt_mat.columns) else pd.Series(dtype=float)

            # 流动性结构因子：amt_cv（成交额稳定度，取负）与 rel_amt（5/60缩量比，取负）
            if len(amt) >= 60:
                a60 = amt.iloc[-60:].replace(0, np.nan).dropna()
                if len(a60) >= 40:
                    mean60 = float(a60.mean())
                    if mean60 > 0:
                        std60 = number(a60.std(ddof=1))
                        if std60 is not None:
                            raw["amt_cv"][s] = -(std60 / mean60)
                        a5 = amt.iloc[-5:].replace(0, np.nan).dropna()
                        if len(a5) >= 3:
                            raw["rel_amt"][s] = -(float(a5.mean()) / mean60)

            vol_ann = None
            if s in ret_mat_60.columns and len(ret_mat_60) == vol_days:
                sr = ret_mat_60[s]
                if np.isfinite(sr).all() and len(amt) >= vol_days and (amt.iloc[-vol_days:] > 0).all():
                    vol_ann = number(sr.std(ddof=1) * math.sqrt(annual_sessions))
                    if vol_ann is not None:
                        raw["low_vol"][s] = -vol_ann

            if len(px) >= 65 and (np.isfinite(px.iloc[-65:]) & (px.iloc[-65:] > 0)).all():
                c_now = float(px.iloc[-1])
                ret_20 = float(c_now / float(px.iloc[-21]) - 1.0)
                raw["rev_20"][s] = -ret_20
                mom_skip5 = float(float(px.iloc[-6]) / float(px.iloc[-61]) - 1.0)
                raw["mom_60_skip5"][s] = mom_skip5

            # Plan E 震荡市日内洗盘反转：20 日累计 (close/open - 1) 取反
            if open_mat is not None and s in open_mat.columns and len(px) >= 20:
                op20 = open_mat[s].reindex(px.index).iloc[-20:].to_numpy(dtype=float)
                cl20 = px.iloc[-20:].to_numpy(dtype=float)
                valid_oc = (op20 > 0) & (cl20 > 0) & np.isfinite(op20) & np.isfinite(cl20)
                if int(valid_oc.sum()) >= 15:
                    raw["intraday_rev_20"][s] = -float(np.sum(cl20[valid_oc] / op20[valid_oc] - 1.0))

        if s in flow_ratio and number(flow_ratio[s]) is not None:
            raw["flow"][s] = float(flow_ratio[s])
        if s in flow_stab and number(flow_stab[s]) is not None:
            raw["flow_stab"][s] = float(flow_stab[s])

        if fundamentals is not None and not fundamentals.empty and s in fundamentals.index:
            row = fundamentals.loc[s]
            for raw_key, col in (
                ("roe", "roe_clean"),
                ("cfoa", "cfoa"),
                ("growth", "growth"),
                ("low_lev", "low_lev"),
            ):
                if col in fundamentals.columns:
                    val = number(row[col])
                    if val is not None:
                        raw[raw_key][s] = val
            # Plan E 盈利估值锚 ep_ttm（优先直读预计算列，否则用 CSMAR 归母净利TTM / (昨收 * 实收资本)）
            if "ep_ttm" in fundamentals.columns and number(row["ep_ttm"]) is not None:
                raw["ep_ttm"][s] = float(row["ep_ttm"])
            elif {"net_profit_ttm", "paid_in_capital"}.issubset(fundamentals.columns):
                np_ttm_v = number(row["net_profit_ttm"])
                pic_v = number(row["paid_in_capital"])
                rc_v = number(raw_closes.get(s))
                if np_ttm_v is not None and pic_v is not None and pic_v > 0 and rc_v is not None and rc_v > 0:
                    mkt_cap = rc_v * pic_v
                    raw["ep_ttm"][s] = float(np.clip(np_ttm_v / mkt_cap, 0.0, 0.30)) if np_ttm_v > 0 else -0.05
    return raw


def select_regime_weights(
    regime: str | None,
    *,
    enable_up_attack: bool = ENABLE_UP_ATTACK,
    weights_by_regime: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    table = weights_by_regime or REGIME_FACTOR_WEIGHTS
    if enable_up_attack and regime == "UP" and weights_by_regime is None:
        return dict(UP_ATTACK_WEIGHTS)
    return dict(table.get(regime or "FLAT", table["FLAT"]))


def score_universe(
    raw_factors: dict[str, dict[str, float]],
    eligible: list[str] | tuple[str, ...],
    target_symbols: list[str] | tuple[str, ...],
    *,
    regime: str | None = "FLAT",
    industries: dict[str, str | None] | None = None,
    weights_by_regime: dict[str, dict[str, float]] | None = None,
    enable_up_attack: bool = ENABLE_UP_ATTACK,
    ind_weight: float = IND_WEIGHT,
    ind_weight_liq: float = IND_WEIGHT_LIQ,
    min_members: int = IND_MIN_MEMBERS,
    missing_policy: str = "renormalize",
) -> dict[str, object]:
    """在 eligible 全域计算混合中性化分位，并按市场状态权重合成综合分。

    missing_policy:
      - "renormalize"（默认，推荐课程口径）：缺因子不补 0/0.5，按该股有效因子权重归一化，
        全缺时不输出虚假分数，并保留 missing_factors 明细；
      - "midpoint"（仅用于严格对照 A12 聚宽历史版本）：缺因子按中位 0.5 填充。
    """
    if missing_policy not in ("renormalize", "midpoint"):
        raise ValueError(f"Unsupported missing_policy: {missing_policy}")

    eligible_set = set(eligible)
    w_cfg = select_regime_weights(
        regime, enable_up_attack=enable_up_attack, weights_by_regime=weights_by_regime,
    )
    active_weights = {k: float(v) for k, v in w_cfg.items() if float(v) > 0}

    ranks: dict[str, dict[str, float]] = {}
    neutralization: dict[str, dict[str, object]] = {}
    coverage: dict[str, int] = {}

    for fname in raw_factors:
        scoped = {s: v for s, v in raw_factors[fname].items() if s in eligible_set and number(v) is not None}
        coverage[fname] = len(scoped)
        if fname == "flow_stab":
            pct = percentiles(scoped)
            cov = {
                "domain_count": len(pct),
                "industry_groups": 0,
                "neutralized_count": 0,
                "neutralization_applied": False,
                "reason": "GLOBAL_BY_RULE",
            }
        else:
            iw = ind_weight_liq if fname in LIQ_STYLE_FACTORS else ind_weight
            pct, cov = hybrid_industry_percentiles(scoped, industries, ind_weight=iw, min_members=min_members)
        ranks[fname] = pct
        neutralization[fname] = cov

    def _score_one(stock: str) -> tuple[float | None, list[str], float]:
        total_s = 0.0
        total_w = 0.0
        missing: list[str] = []
        weight_sum_all = sum(active_weights.values())
        for fname, fw in active_weights.items():
            val = ranks.get(fname, {}).get(stock)
            if val is None:
                missing.append(fname)
                if missing_policy == "midpoint":
                    total_s += fw * 0.5
                    total_w += fw
                continue
            total_s += fw * val
            total_w += fw
        if total_w <= 0:
            return None, missing, 0.0
        return total_s / total_w, missing, (total_w / weight_sum_all if weight_sum_all > 0 else 0.0)

    all_scores: dict[str, float] = {}
    missing_factors: dict[str, list[str]] = {}
    weight_coverage: dict[str, float] = {}
    for s in eligible:
        sc, miss, wcov = _score_one(s)
        if sc is not None:
            all_scores[s] = sc
        if miss:
            missing_factors[s] = miss
        weight_coverage[s] = wcov

    target_set = list(dict.fromkeys(target_symbols))
    scores = {s: all_scores[s] for s in target_set if s in all_scores}
    ranked_symbols = sorted(scores, key=lambda s: (-scores[s], s))

    return {
        "factor_version": FACTOR_VERSION,
        "regime": regime or "FLAT",
        "weights_used": active_weights,
        "missing_policy": missing_policy,
        "scores": scores,
        "all_scores": all_scores,
        "ranked_symbols": ranked_symbols,
        "factor_ranks": ranks,
        "factor_coverage": coverage,
        "neutralization_info": neutralization,
        "missing_factors": {s: missing_factors[s] for s in target_set if s in missing_factors},
        "weight_coverage": {s: weight_coverage.get(s, 0.0) for s in target_set},
    }


def combine_with_news(
    factor_scores: dict[str, float],
    news_scores: dict[str, float] | None = None,
    *,
    news_weight: float = 0.15,
    positive_scale: float = 1.0,
    negative_scale: float = 1.0,
    candidate_positive_scale: float = 1.0,
    event_candidates: set[str] | tuple[str, ...] | list[str] = (),
) -> dict[str, float]:
    """将因子分与新闻分 [-1, 1] 合成；支持非对称权重抑制“报喜不报忧”正向噪音，严格拒绝旧百分制新闻分。

    - 负向新闻 (nv < 0)：按 news_weight * negative_scale 扣分（全力避雷）；
    - 正文确认的事件候选池 C (nv > 0 且在 event_candidates)：按 news_weight * candidate_positive_scale 加分；
    - 普通正向新闻 (nv > 0 且非事件候选 C)：按 news_weight * positive_scale 折扣加分，避免公关利好追高。
    """
    news_scores = news_scores or {}
    cand_set = set(event_candidates or ())
    combined: dict[str, float] = {}
    for s, fval in factor_scores.items():
        fv = number(fval)
        if fv is None:
            continue
        nv_raw = news_scores.get(s, 0.0)
        nv = number(nv_raw)
        if nv is None:
            raise ValueError(f"新闻分非有限数值: {s}={nv_raw!r}")
        if nv < -1.0 - 1e-9 or nv > 1.0 + 1e-9:
            raise ValueError(f"拒绝超出 [-1, 1] 尺度（疑似旧百分制）的新闻分: {s}={nv}")
        if nv < 0.0:
            eff_w = news_weight * negative_scale
        elif nv > 0.0 and s in cand_set:
            eff_w = news_weight * candidate_positive_scale
        elif nv > 0.0:
            eff_w = news_weight * positive_scale
        else:
            eff_w = news_weight
        combined[s] = fv + eff_w * nv
    return combined
