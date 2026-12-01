"""学校真实数据口径一键核验脚本（支持离线样本复核与校园网/VPN 实盘库直测）。

核验 4 项关键口径：
1. daily_bars.amount 与 moneyflow_daily.*_amount 的金额单位比值；
2. adjustment_factors 在真实除权除息日的复权方向（close * adj vs close / adj）；
3. market.index.daily_bars（000905 中证500）真实历史覆盖长度；
4. fundamental.csmar 三表（资产负债表/利润表/现金流量表）DeclareDate 非空率与字段可读性。

用法：
  # 离线复核本地已下载样本（无需校园网）：
  .venv/bin/python scripts/verify_school_data_conventions.py --offline-samples

  # 连接校园网或学校 VPN 后直测学校研究库（只读查询，结果同步保存到 output/data-fields/school_data_audit.json）：
  .venv/bin/python scripts/verify_school_data_conventions.py
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from arena_sdk.data import DataRequest
from research_common import connect, explain_error, last_closed_date, preflight, settings

SAMPLE_DIR = ROOT / "data" / "all-resource-samples"
REPORT_PATH = ROOT / "output" / "data-fields" / "school_data_audit.json"


def _check_amount_and_moneyflow(db: pd.DataFrame, mf: pd.DataFrame) -> dict:
    db = db.copy()
    mf = mf.copy()
    db["symbol"] = db["symbol"].astype(str).str.zfill(6)
    mf["symbol"] = mf["symbol"].astype(str).str.zfill(6)
    db["trading_date"] = pd.to_datetime(db["trading_date"]).dt.strftime("%Y-%m-%d")
    mf["trading_date"] = pd.to_datetime(mf["trading_date"]).dt.strftime("%Y-%m-%d")

    valid_db = db[(db["volume"] > 0) & (db["close"] > 0) & (db["amount"] > 0)].copy()
    valid_db["amt_over_vol_close"] = valid_db["amount"] / (valid_db["volume"] * valid_db["close"])
    vol_close_median = float(valid_db["amt_over_vol_close"].median()) if not valid_db.empty else None

    buy_cols = [c for c in mf.columns if c.startswith("buy_") and c.endswith("_amount")]
    mf["total_buy_amt"] = mf[buy_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    merged = mf.merge(valid_db[["symbol", "trading_date", "amount"]], on=["symbol", "trading_date"], how="inner")
    merged = merged[(merged["total_buy_amt"] > 0) & (merged["amount"] > 0)]
    mf_ratio_median = float((merged["total_buy_amt"] / merged["amount"]).median()) if not merged.empty else None

    db_unit = "元（已实证）" if (vol_close_median is not None and 0.9 <= vol_close_median <= 1.1) else "待复核"
    if mf_ratio_median is not None and 0.9e-4 <= mf_ratio_median <= 1.1e-4:
        mf_unit = "万元（flow_unit_scale=10000.0 已实证）"
    elif mf_ratio_median is not None and 0.9 <= mf_ratio_median <= 1.1:
        mf_unit = "元（flow_unit_scale=1.0）"
    else:
        mf_unit = "待复核"

    return {
        "rows_checked_daily_bars": int(len(valid_db)),
        "median_amount_over_volume_times_close": round(vol_close_median, 6) if vol_close_median else None,
        "daily_bars_amount_unit": db_unit,
        "rows_checked_moneyflow": int(len(merged)),
        "median_mf_buy_over_daily_amount": round(mf_ratio_median, 8) if mf_ratio_median else None,
        "moneyflow_amount_unit": mf_unit,
    }


def _check_adjustment_direction(db: pd.DataFrame, adj: pd.DataFrame) -> dict:
    db = db.copy()
    adj = adj.copy()
    db["symbol"] = db["symbol"].astype(str).str.zfill(6)
    adj["symbol"] = adj["symbol"].astype(str).str.zfill(6)
    db["trading_date"] = pd.to_datetime(db["trading_date"]).dt.strftime("%Y-%m-%d")
    adj["trading_date"] = pd.to_datetime(adj["trading_date"]).dt.strftime("%Y-%m-%d")

    m = db[["symbol", "trading_date", "close", "pre_close"]].merge(
        adj[["symbol", "trading_date", "adjustment_factor"]],
        on=["symbol", "trading_date"],
        how="inner",
    ).sort_values(["symbol", "trading_date"])

    events = []
    for sym, grp in m.groupby("symbol"):
        grp = grp.reset_index(drop=True)
        for i in range(1, len(grp)):
            f_prev = float(grp.loc[i - 1, "adjustment_factor"])
            f_curr = float(grp.loc[i, "adjustment_factor"])
            if f_prev <= 0 or f_curr <= 0 or abs(f_curr - f_prev) / f_prev < 1e-4:
                continue
            c_prev = float(grp.loc[i - 1, "close"])
            pre_curr = float(grp.loc[i, "pre_close"])
            c_curr = float(grp.loc[i, "close"])
            if c_prev <= 0 or pre_curr <= 0 or c_curr <= 0:
                continue
            # 理论真实日收益：close_t / pre_close_t - 1（因 pre_close 已按除权除息调整）
            true_ret = c_curr / pre_curr - 1.0
            mul_ret = (c_curr * f_curr) / (c_prev * f_prev) - 1.0
            div_ret = (c_curr / f_curr) / (c_prev / f_prev) - 1.0
            err_mul = abs(mul_ret - true_ret)
            err_div = abs(div_ret - true_ret)
            events.append({
                "symbol": sym,
                "ex_date": grp.loc[i, "trading_date"],
                "adj_prev": round(f_prev, 6),
                "adj_curr": round(f_curr, 6),
                "close_prev": round(c_prev, 4),
                "pre_close_curr": round(pre_curr, 4),
                "close_curr": round(c_curr, 4),
                "true_ret": round(true_ret, 6),
                "mul_ret_err": round(err_mul, 6),
                "div_ret_err": round(err_div, 6),
                "winner": "close * adj" if err_mul < err_div else "close / adj",
            })

    if not events:
        return {
            "ex_dividend_events_found": 0,
            "conclusion": "未命中真实除权日（离线 4 天样本窗口过短，请连校园网/VPN 运行无参实测）",
            "samples": [],
        }

    mul_wins = sum(1 for e in events if e["winner"] == "close * adj")
    div_wins = len(events) - mul_wins
    if mul_wins > 0 and div_wins == 0:
        conclusion = "VERIFIED: close * adjustment_factor（乘法复权完全吻合真实除权日）"
    elif div_wins > 0 and mul_wins == 0:
        conclusion = "ACTION_REQUIRED: close / adjustment_factor（请立刻修改 stock_pool.py 与 factors.py！）"
    else:
        conclusion = f"MIXED_RESULTS (mul={mul_wins}, div={div_wins})，请人工检查样本"

    return {
        "ex_dividend_events_found": len(events),
        "mul_wins": mul_wins,
        "div_wins": div_wins,
        "conclusion": conclusion,
        "samples": events[:10],
    }


def _check_csmar_declare_date(frames: dict[str, pd.DataFrame]) -> dict:
    summary = {}
    for name, df in frames.items():
        total = int(len(df))
        a_only = df[df["Typrep"].astype(str) == "A"] if "Typrep" in df.columns else df
        a_count = int(len(a_only))
        if "DeclareDate" in a_only.columns and a_count > 0:
            non_null = int(a_only["DeclareDate"].notna().sum())
            non_empty = int(a_only["DeclareDate"].dropna().astype(str).str.strip().ne("").sum())
        else:
            non_null = non_empty = 0
        summary[name] = {
            "total_rows": total,
            "consolidated_A_rows": a_count,
            "declare_date_non_empty": non_empty,
            "declare_date_coverage": round(non_empty / a_count, 4) if a_count else 0.0,
        }
    return summary


def run_offline() -> dict:
    db = pd.read_csv(SAMPLE_DIR / "market.stock.daily_bars.csv", dtype={"symbol": str})
    mf = pd.read_csv(SAMPLE_DIR / "market.stock.moneyflow_daily.csv", dtype={"symbol": str})
    adj = pd.read_csv(SAMPLE_DIR / "market.stock.adjustment_factors.csv", dtype={"symbol": str})
    idx = pd.read_csv(SAMPLE_DIR / "market.index.daily_bars.csv", dtype={"symbol": str})
    csmar = {
        "balance_sheet": pd.read_csv(SAMPLE_DIR / "fundamental.csmar.balance_sheet.csv"),
        "income_statement": pd.read_csv(SAMPLE_DIR / "fundamental.csmar.income_statement.csv"),
        "cash_flow": pd.read_csv(SAMPLE_DIR / "fundamental.csmar.cash_flow.csv"),
    }
    idx_500 = idx[idx["symbol"].astype(str) == "000905"]
    return {
        "mode": "offline-samples",
        "units": _check_amount_and_moneyflow(db, mf),
        "adjustment_direction": _check_adjustment_direction(db, adj),
        "csi500_index": {
            "rows": int(len(idx_500)),
            "min_date": str(idx_500["trading_date"].min()) if not idx_500.empty else None,
            "max_date": str(idx_500["trading_date"].max()) if not idx_500.empty else None,
        },
        "csmar_declare_date": _check_csmar_declare_date(csmar),
    }


def run_live() -> dict:
    cfg = settings()
    preflight(cfg)
    with connect(cfg, timeout_seconds=30) as remote:
        cal = remote.data.query(DataRequest(
            resource_id="reference.market.trading_calendar",
            start_date=date(2024, 1, 1),
            end_date=date.today(),
            fields=("exchange", "cal_date", "is_open"),
        )).read_all()
        end_d = last_closed_date(cal)
        start_1y = end_d - timedelta(days=400)
        start_recent = end_d - timedelta(days=20)

        # 1) 复权方向核验（用分红频繁的代表股拉近 400 天）
        probe_syms = ("000001", "600000", "600519", "601318", "600036", "000333", "601088", "600900")
        db_1y = remote.data.query(DataRequest(
            resource_id="market.stock.daily_bars",
            symbols=probe_syms,
            start_date=start_1y,
            end_date=end_d,
            fields=("symbol", "trading_date", "close", "pre_close", "volume", "amount"),
        )).read_all()
        adj_1y = remote.data.query(DataRequest(
            resource_id="market.stock.adjustment_factors",
            symbols=probe_syms,
            start_date=start_1y,
            end_date=end_d,
            fields=("symbol", "trading_date", "adjustment_factor"),
        )).read_all()

        # 2) 资金流与成交额单位复核（近 20 天）
        mf_recent = remote.data.query(DataRequest(
            resource_id="market.stock.moneyflow_daily",
            symbols=probe_syms[:4],
            start_date=start_recent,
            end_date=end_d,
            fields=(
                "symbol", "trading_date",
                "buy_sm_amount", "buy_md_amount", "buy_lg_amount", "buy_elg_amount",
                "net_mf_amount",
            ),
        )).read_all()

        # 3) 中证 500 指数日线覆盖长度
        idx_500 = remote.data.query(DataRequest(
            resource_id="market.index.daily_bars",
            symbols=("000905",),
            start_date=date(2024, 1, 1),
            end_date=end_d,
            fields=("symbol", "trading_date", "close", "pre_close"),
        )).read_all()

        # 4) CSMAR 三表 DeclareDate 非空率（取最近一天中证 500 前 30 只成分股近 2 年财报）
        uni = remote.data.query(DataRequest(
            resource_id="reference.stock.index_universe_daily",
            start_date=end_d - timedelta(days=10),
            end_date=end_d,
            fields=("symbol", "trading_date", "is_csi500"),
        )).read_all()
        uni_500 = uni[uni["is_csi500"].astype(str).isin(("1", "True", "true"))]
        sample_30 = tuple(sorted(uni_500["symbol"].astype(str).str.zfill(6).unique())[:30]) or probe_syms
        csmar_start = end_d - timedelta(days=760)
        csmar_frames = {
            "balance_sheet": remote.data.query(DataRequest(
                resource_id="fundamental.csmar.balance_sheet",
                symbols=sample_30, start_date=csmar_start, end_date=end_d,
                fields=("Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect", "A001000000", "A003100000"),
            )).read_all(),
            "income_statement": remote.data.query(DataRequest(
                resource_id="fundamental.csmar.income_statement",
                symbols=sample_30, start_date=csmar_start, end_date=end_d,
                fields=("Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect", "B001100000", "B002000101"),
            )).read_all(),
            "cash_flow": remote.data.query(DataRequest(
                resource_id="fundamental.csmar.cash_flow",
                symbols=sample_30, start_date=csmar_start, end_date=end_d,
                fields=("Stkcd", "Accper", "Typrep", "DeclareDate", "IfCorrect", "C001000000"),
            )).read_all(),
        }

    return {
        "mode": "live-campus-research",
        "as_of_closed_date": end_d.isoformat(),
        "units": _check_amount_and_moneyflow(db_1y, mf_recent),
        "adjustment_direction": _check_adjustment_direction(db_1y, adj_1y),
        "csi500_index": {
            "rows": int(len(idx_500)),
            "min_date": str(idx_500["trading_date"].min()) if not idx_500.empty else None,
            "max_date": str(idx_500["trading_date"].max()) if not idx_500.empty else None,
        },
        "csmar_declare_date": _check_csmar_declare_date(csmar_frames),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-samples", action="store_true", help="仅核验本地 data/all-resource-samples")
    args = parser.parse_args()
    try:
        report = run_offline() if args.offline_samples else run_live()
    except Exception as exc:
        print(f"核验未完成：{explain_error(exc)}")
        return 1

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告已保存至：{REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
