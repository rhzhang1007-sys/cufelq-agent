# -*- coding: utf-8 -*-
"""第 2 步（纯离线读本地缓存，无需校园网）：同引擎运行“纯因子 vs 因子+新闻”本地 A/B 回测与新闻独立检验。

核心特点：
1. 100% 复用正式 submission/ 代码（股池分类、V11 六因子、统一新闻、方案 B initialize_execution）；
2. 严格防前视截断：每日仅可见 trading_date 之前已收盘行情、财报与新闻；
3. 同引擎真实撮合：次日真实开盘价成交、T+1 锁仓、100 股整手、涨跌停限制、双边 0.15% 滑点、
   0.025% 佣金、0.05% 卖出印花税；
4. LLM 响应按 prompt+schema 哈希落盘缓存到 output/local-backtest/llm_cache/，中断可续跑，
   后续微调新闻权重（如 --weights 0.15,0.10,0.05）零 token 消耗、几秒出对比报告。

用法示例：
  # 1) 先用纯规则零花费快速验通整套回测引擎（约 15 秒）：
  .venv/bin/python scripts/run_local_news_ab_backtest.py --cache data/local-backtest/latest --llm rule

  # 2) 用 .env 真实大模型跑正式 A/B 回测（自动缓存 LLM 结果，并同时比较 0.15 / 0.10 / 0.05 三档权重）：
  .venv/bin/python scripts/run_local_news_ab_backtest.py --cache data/local-backtest/latest --llm env --weights 0.15,0.10,0.05
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time as dtime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time as clock_time
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from arena_sdk.account import AccountState, Position, RebalancePolicy
from arena_sdk.agent import ExecutionInitializationContext, ExecutionSchedule
from submission.agent import (
    Agent,
    _benchmark_close_series,
    _extract_raw_prev_closes,
    to_plan,
)
from submission.factors import (
    BALANCE_RESOURCE,
    CASHFLOW_RESOURCE,
    INCOME_RESOURCE,
    build_adjusted_open_panel,
    build_adjusted_panels,
    compute_moneyflow_factors,
    compute_raw_factors,
    fetch_csmar_fundamentals,
    score_universe,
)
from submission.news import NEWS_RESOURCE, run_course_news_study
from submission.portfolio import (
    compute_adv_20d,
    compute_stock_risk_controls,
    resolve_market_state,
)
from submission.stock_pool import (
    ADJUSTMENTS,
    BARS,
    BENCHMARK,
    CALENDAR,
    CSI500,
    FLOW,
    POOL,
    SECURITIES,
    STYLE,
    UNIVERSE,
    attach_event_candidates,
    build_classified_pool,
    calendar_days,
)

BEIJING = timezone(timedelta(hours=8))

# 撮合参数（与聚宽方案 B 对照口径完全一致）
INITIAL_CASH = 1_000_000.0
SLIPPAGE_RATE = 0.0015
BUY_COMMISSION = 0.00025
SELL_COMMISSION = 0.00025
SELL_STAMP_TAX = 0.0005
CASH_BUFFER = 0.003
EST_BUY_COST = SLIPPAGE_RATE + BUY_COMMISSION + 0.0005


class _SimpleQueryResult:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def iter_batches(self):
        if not self._df.empty:
            yield self._df.copy()

    def read_all(self) -> pd.DataFrame:
        return self._df.copy()


class LocalCachedDataPort:
    """基于 data/local-backtest/ 离线缓存实现的严格防前视 DataPort。"""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.news_dir = cache_dir / "news"
        self.cutoff_date: date | None = None
        self._news_mem: dict[str, list[dict]] = {}

        def _read_csv(name: str, str_cols=(), date_cols=()) -> pd.DataFrame:
            p = cache_dir / name
            if not p.is_file():
                return pd.DataFrame()
            dtype = {c: str for c in str_cols}
            df = pd.read_csv(p, dtype=dtype)
            for c in str_cols:
                if c in df.columns:
                    df[c] = df[c].astype(str).str.strip()
                    if c in ("symbol", "Stkcd"):
                        df[c] = df[c].str.replace(r"\.0$", "", regex=True).str.zfill(6)
            for c in date_cols:
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
            return df

        self.frames: dict[str, pd.DataFrame] = {
            CALENDAR: _read_csv("trading_calendar.csv", date_cols=("cal_date",)),
            SECURITIES: _read_csv("securities.csv", str_cols=("symbol",), date_cols=("listing_start_date", "listing_end_date")),
            UNIVERSE: _read_csv("index_universe_daily.csv", str_cols=("symbol",), date_cols=("trading_date",)),
            BENCHMARK: _read_csv("index_daily_bars.csv", str_cols=("symbol",), date_cols=("trading_date",)),
            BARS: _read_csv("daily_bars.csv", str_cols=("symbol",), date_cols=("trading_date",)),
            ADJUSTMENTS: _read_csv("adjustment_factors.csv", str_cols=("symbol",), date_cols=("trading_date",)),
            FLOW: _read_csv("moneyflow_daily.csv", str_cols=("symbol",), date_cols=("trading_date",)),
            BALANCE_RESOURCE: _read_csv("csmar_balance.csv", str_cols=("Stkcd", "Typrep"), date_cols=("Accper", "DeclareDate")),
            INCOME_RESOURCE: _read_csv("csmar_income.csv", str_cols=("Stkcd", "Typrep"), date_cols=("Accper", "DeclareDate")),
            CASHFLOW_RESOURCE: _read_csv("csmar_cashflow.csv", str_cols=("Stkcd", "Typrep"), date_cols=("Accper", "DeclareDate")),
        }

    def set_cutoff(self, max_visible_date: date) -> None:
        self.cutoff_date = max_visible_date

    def _load_news_day(self, day_str: str) -> list[dict]:
        if day_str in self._news_mem:
            return self._news_mem[day_str]
        p = self.news_dir / f"{day_str}.json"
        if not p.is_file():
            self._news_mem[day_str] = []
            return []
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            recs = list(payload.get("records") or [])
        except Exception:
            recs = []
        self._news_mem[day_str] = recs
        return recs

    def query(self, request) -> _SimpleQueryResult:
        res_id = request.resource_id
        fields = list(request.fields or ())
        start_d = request.start_date
        end_d = request.end_date
        if self.cutoff_date is not None:
            if end_d is None or end_d > self.cutoff_date:
                end_d = self.cutoff_date

        if res_id == NEWS_RESOURCE:
            if start_d is None or end_d is None or start_d > end_d:
                return _SimpleQueryResult(pd.DataFrame(columns=fields))
            rows = []
            cur = start_d
            while cur <= end_d:
                for rec in self._load_news_day(cur.isoformat()):
                    rows.append({f: rec.get(f) for f in fields})
                cur += timedelta(days=1)
            return _SimpleQueryResult(pd.DataFrame(rows, columns=fields))

        df = self.frames.get(res_id)
        if df is None or df.empty:
            return _SimpleQueryResult(pd.DataFrame(columns=fields))

        sub = df
        # 严格防前视时间截断
        if res_id in (BARS, ADJUSTMENTS, FLOW, BENCHMARK, UNIVERSE):
            if start_d is not None:
                sub = sub[sub["trading_date"] >= start_d]
            if end_d is not None:
                sub = sub[sub["trading_date"] <= end_d]
        elif res_id in (BALANCE_RESOURCE, INCOME_RESOURCE, CASHFLOW_RESOURCE):
            if start_d is not None:
                sub = sub[sub["Accper"] >= start_d]
            if end_d is not None:
                sub = sub[sub["Accper"] <= end_d]

        if request.symbols is not None:
            sym_set = {str(s).zfill(6) for s in request.symbols}
            if "symbol" in sub.columns:
                sub = sub[sub["symbol"].isin(sym_set)]
            elif "Stkcd" in sub.columns:
                sub = sub[sub["Stkcd"].isin(sym_set)]

        if fields:
            out = pd.DataFrame(index=sub.index)
            for f in fields:
                out[f] = sub[f] if f in sub.columns else None
            sub = out.reset_index(drop=True)
        return _SimpleQueryResult(sub)


class DiskCachedLLMClient:
    """磁盘缓存包装器：按 (method, prompt, schema) 哈希缓存真实 LLM 返回；
    在 --llm cache 模式下若股池调整导致批次重组，可按 document_id 自动复用已落盘的真实 LLM 事件（0 token）。"""

    def __init__(self, inner, cache_dir: Path, *, verbose: bool = True):
        self.inner = inner
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.hits = 0
        self.doc_hits = 0
        self.misses = 0
        self.current_day_label = ""
        self.day_call_seq = 0
        self._events_by_doc: dict[str, list[dict]] = {}
        if inner is None:
            self._index_cached_events()

    def _index_cached_events(self) -> None:
        import re as _re
        self._re_doc = _re.compile(r'"document_id"\s*:\s*"([^"]+)"')
        for p in sorted(self.cache_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                evs = (data.get("content") or {}).get("events") or []
                for ev in evs:
                    did = str(ev.get("document_id") or "").strip()
                    if did:
                        self._events_by_doc.setdefault(did, []).append(ev)
            except Exception:
                continue

    def set_day(self, day_label: str) -> None:
        self.current_day_label = day_label
        self.day_call_seq = 0

    def _cache_key(self, kind: str, prompt: str, schema=None) -> str:
        raw = json.dumps({"kind": kind, "prompt": prompt, "schema": schema}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def generate_json(self, prompt: str, *, schema=None, **kwargs):
        self.day_call_seq += 1
        key = self._cache_key("json", prompt, schema)
        p = self.cache_dir / f"{key}.json"
        if p.is_file():
            self.hits += 1
            data = json.loads(p.read_text(encoding="utf-8"))
            ev_n = len(data["content"].get("events", [])) if isinstance(data.get("content"), dict) else 0
            if self.verbose:
                print(f"    [LLM {self.current_day_label} 第{self.day_call_seq}批] 命中本地缓存 | 事件 {ev_n} 条", flush=True)
            return SimpleNamespace(content=data["content"], raw_text=data.get("raw_text", ""))
        if self.inner is None and self._events_by_doc:
            prompt_dids = self._re_doc.findall(prompt)
            matched_evs: list[dict] = []
            seen_keys: set[tuple[str, str, str]] = set()
            for did in prompt_dids:
                for ev in self._events_by_doc.get(did, ()):
                    dedup_k = (did, str(ev.get("symbol", "")), str(ev.get("event_type", "")))
                    if dedup_k not in seen_keys:
                        seen_keys.add(dedup_k)
                        matched_evs.append(ev)
            if matched_evs:
                self.hits += 1
                self.doc_hits += 1
                return SimpleNamespace(content={"events": matched_evs}, raw_text="")
        self.misses += 1
        if self.inner is None:
            if self.verbose:
                print(f"    [LLM {self.current_day_label} 第{self.day_call_seq}批] 缓存未命中（cache-only 模式跳过 API 调用，降级规则）", flush=True)
            raise RuntimeError("CACHE_ONLY_MISS")
        if self.verbose:
            print(f"    [LLM {self.current_day_label} 第{self.day_call_seq}批] 正在调用真实模型（prompt={len(prompt.encode('utf-8'))/1024:.1f}KB）...", flush=True)
        t_call = clock_time.monotonic()
        try:
            res = self.inner.generate_json(prompt, schema=schema, **kwargs)
        except Exception as exc:
            dt = clock_time.monotonic() - t_call
            if self.verbose:
                print(f"    [LLM {self.current_day_label} 第{self.day_call_seq}批] ❌ 失败（耗时 {dt:.1f}s）: {str(getattr(exc, 'error_info', exc))[:220]}", flush=True)
            raise
        dt = clock_time.monotonic() - t_call
        p.write_text(
            json.dumps({"content": res.content, "raw_text": getattr(res, "raw_text", "")}, ensure_ascii=False),
            encoding="utf-8",
        )
        ev_n = len(res.content.get("events", [])) if isinstance(res.content, dict) else 0
        if self.verbose:
            print(f"    [LLM {self.current_day_label} 第{self.day_call_seq}批] 完成 | 耗时 {dt:.1f}s | 提取事件 {ev_n} 条（已落盘缓存）", flush=True)
        return res

    def generate_text(self, prompt: str, **kwargs):
        key = self._cache_key("text", prompt, None)
        p = self.cache_dir / f"{key}.json"
        if p.is_file():
            self.hits += 1
            data = json.loads(p.read_text(encoding="utf-8"))
            return SimpleNamespace(content=data["content"])
        self.misses += 1
        res = self.inner.generate_text(prompt, **kwargs)
        p.write_text(json.dumps({"content": res.content}, ensure_ascii=False), encoding="utf-8")
        return res


class SimPortfolio:
    """严格对齐 A 股真实规则的本地模拟账户（次日开盘价成交、T+1、100 股整手、涨跌停、滑点与税费）。"""

    def __init__(self, name: str, initial_cash: float = INITIAL_CASH):
        self.name = name
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: dict[str, int] = {}         # symbol -> total shares (100 股整数倍)
        self.sellable: dict[str, int] = {}          # symbol -> T+1 sellable shares at day start
        self.last_price: dict[str, float] = {}
        self.nav_history: list[float] = [1.0]
        self.total_turnover: float = 0.0
        self.total_fees: float = 0.0
        self.trade_count: int = 0
        self.daily_records: list[dict] = []

    def begin_day_t1_unlock(self) -> None:
        self.sellable = {s: qty for s, qty in self.positions.items() if qty > 0}

    def mark_equity(self, price_map: dict[str, float]) -> float:
        mv = 0.0
        for s, qty in self.positions.items():
            if qty <= 0:
                continue
            px = price_map.get(s) or self.last_price.get(s) or 0.0
            if px > 0:
                self.last_price[s] = px
            mv += qty * (self.last_price.get(s, 0.0))
        return self.cash + mv

    def build_init_context(self, trading_date: date, prev_close_map: dict[str, float]) -> ExecutionInitializationContext:
        equity = self.mark_equity(prev_close_map)
        pos_objs: dict[str, Position] = {}
        for s, qty in sorted(self.positions.items()):
            if qty <= 0:
                continue
            px = prev_close_map.get(s) or self.last_price.get(s) or 0.0
            mv = qty * px
            w = (mv / equity) if equity > 0 else 0.0
            pos_objs[s] = Position(
                symbol=s,
                quantity=float(qty),
                mark_price=float(px),
                market_value=float(mv),
                weight=float(w),
                sellable_quantity=float(self.sellable.get(s, 0)),
                mark_is_stale=False,
            )
        acct = AccountState(
            as_of=datetime.combine(trading_date, dtime(9, 15), BEIJING),
            market_sequence=None,
            equity=float(equity),
            nav=float(equity / self.initial_cash),
            cash=float(self.cash),
            positions=pos_objs,
        )
        policy = RebalancePolicy(
            min_interval_minutes=0,
            max_rebalances_per_day=48,
            rebalances_used=0,
            remaining_rebalances=48,
            next_allowed_at=None,
            can_rebalance=True,
            denial_code=None,
        )
        return ExecutionInitializationContext(
            trading_date=trading_date,
            run_time=datetime.combine(trading_date, dtime(9, 25), BEIJING),
            account=acct,
            schedule=ExecutionSchedule(decision_interval_minutes=5),
            rebalance_policy=policy,
        )

    def execute_at_open(
        self,
        target_weights: dict[str, float],
        trading_enabled: bool,
        day_bars: dict[str, dict[str, float]],
    ) -> dict[str, list[str]]:
        sold_syms: list[str] = []
        bought_syms: list[str] = []
        if not trading_enabled:
            return {"sold": sold_syms, "bought": bought_syms}

        open_prices = {s: row["open"] for s, row in day_bars.items() if row.get("open", 0.0) > 0}
        equity = self.mark_equity(open_prices)
        if equity <= 0:
            return {"sold": sold_syms, "bought": bought_syms}

        def _is_buy_blocked(sym: str) -> bool:
            row = day_bars.get(sym)
            if not row or row.get("open", 0.0) <= 0 or row.get("volume", 0.0) <= 0:
                return True
            pre = row.get("pre_close", 0.0)
            if pre > 0 and row["open"] >= pre * 1.098:
                return True
            return False

        def _is_sell_blocked(sym: str) -> bool:
            row = day_bars.get(sym)
            if not row or row.get("open", 0.0) <= 0 or row.get("volume", 0.0) <= 0:
                return True
            pre = row.get("pre_close", 0.0)
            if pre > 0 and row["open"] <= pre * 0.902:
                return True
            return False

        # 1) 先卖后买（遵守 T+1、100 股整手、跌停/停牌不可卖）
        for s in sorted(list(self.positions.keys())):
            qty = self.positions.get(s, 0)
            if qty <= 0:
                continue
            tgt_w = float(target_weights.get(s, 0.0))
            px = open_prices.get(s, self.last_price.get(s, 0.0))
            if px <= 0:
                continue
            cur_w = (qty * px) / equity
            if tgt_w >= cur_w - 1e-4 or _is_sell_blocked(s):
                continue
            avail_sell = self.sellable.get(s, 0)
            if avail_sell <= 0:
                continue
            if tgt_w <= 1e-6:
                sell_qty = avail_sell
            else:
                tgt_qty = int(tgt_w * equity / px / 100.0) * 100
                sell_qty = int(max(0, min(avail_sell, qty - tgt_qty)) // 100) * 100
            if sell_qty < 100 and tgt_w > 1e-6:
                continue
            if sell_qty <= 0:
                continue
            exec_px = px * (1.0 - SLIPPAGE_RATE)
            gross = sell_qty * exec_px
            fee = gross * (SELL_COMMISSION + SELL_STAMP_TAX)
            self.cash += gross - fee
            self.positions[s] = qty - sell_qty
            self.sellable[s] = max(0, avail_sell - sell_qty)
            if self.positions[s] <= 0:
                self.positions.pop(s, None)
                self.sellable.pop(s, None)
            self.total_turnover += gross
            self.total_fees += fee
            self.trade_count += 1
            sold_syms.append(s)

        # 2) 再买（按剩余可用现金 + 100 股整手 + 涨停/停牌不可买）
        equity = self.mark_equity(open_prices)
        buy_cands = []
        for s, tgt_w in sorted(target_weights.items(), key=lambda kv: (-kv[1], kv[0])):
            if tgt_w <= 1e-6 or _is_buy_blocked(s):
                continue
            px = open_prices.get(s, 0.0)
            if px <= 0:
                continue
            cur_qty = self.positions.get(s, 0)
            tgt_qty = int(tgt_w * equity / px / 100.0) * 100
            delta = tgt_qty - cur_qty
            if delta >= 100:
                buy_cands.append((s, delta, px))

        if buy_cands:
            rem_cash = max(0.0, self.cash * (1.0 - CASH_BUFFER))
            need = sum(d * p * (1.0 + EST_BUY_COST) for _, d, p in buy_cands)
            scale = min(1.0, rem_cash / need) if need > 0 else 0.0
            for s, delta, px in buy_cands:
                buy_qty = int(delta * scale // 100) * 100
                if buy_qty < 100:
                    continue
                exec_px = px * (1.0 + SLIPPAGE_RATE)
                gross = buy_qty * exec_px
                fee = gross * BUY_COMMISSION
                total_cost = gross + fee
                if total_cost > self.cash:
                    continue
                self.cash -= total_cost
                self.positions[s] = self.positions.get(s, 0) + buy_qty
                self.last_price[s] = px
                self.total_turnover += gross
                self.total_fees += fee
                self.trade_count += 1
                bought_syms.append(s)

        return {"sold": sold_syms, "bought": bought_syms}

    def close_day_mark(self, trading_date: date, close_prices: dict[str, float], mode: str, trades: dict) -> float:
        equity = self.mark_equity(close_prices)
        nav = equity / self.initial_cash
        self.nav_history.append(nav)
        pos_val = equity - self.cash
        self.daily_records.append({
            "date": trading_date.isoformat(),
            "nav": round(nav, 6),
            "equity": round(equity, 2),
            "exposure": round(pos_val / equity, 4) if equity > 0 else 0.0,
            "holdings": len(self.positions),
            "mode": mode,
            "bought": trades["bought"],
            "sold": trades["sold"],
        })
        return nav


def _compute_metrics(navs: list[float], bench_navs: list[float], total_turnover: float, total_fees: float, trade_count: int, initial_cash: float) -> dict[str, float]:
    arr = np.array(navs, dtype=float)
    b_arr = np.array(bench_navs, dtype=float)
    cum_ret = float(arr[-1] / arr[0] - 1.0) if len(arr) >= 2 else 0.0
    bench_ret = float(b_arr[-1] / b_arr[0] - 1.0) if len(b_arr) >= 2 else 0.0
    excess = cum_ret - bench_ret
    peaks = np.maximum.accumulate(arr)
    dd = float(np.max(1.0 - arr / np.where(peaks > 0, peaks, 1.0))) if len(arr) >= 2 else 0.0
    daily_rets = np.diff(arr) / arr[:-1] if len(arr) >= 2 else np.array([0.0])
    vol_ann = float(np.std(daily_rets, ddof=1) * math.sqrt(252)) if len(daily_rets) >= 2 else 0.0
    sharpe = float((np.mean(daily_rets) * 252) / vol_ann) if vol_ann > 1e-9 else 0.0
    return {
        "cum_ret": round(cum_ret, 6),
        "bench_ret": round(bench_ret, 6),
        "excess_ret": round(excess, 6),
        "max_dd": round(dd, 6),
        "vol_ann": round(vol_ann, 6),
        "sharpe": round(sharpe, 4),
        "turnover_ratio": round(total_turnover / initial_cash, 4),
        "total_fees": round(total_fees, 2),
        "trade_count": int(trade_count),
    }


def _evaluate_news_signals_forward(
    signal_rows: list[dict],
    adj_close_by_day: dict[tuple[str, date], float],
    bench_close_by_day: dict[date, float],
    sessions: list[date],
) -> dict[str, dict]:
    """用真实复权收盘价检验新闻分、事件候选与风控标签在 T+1/T+3/T+5 相对中证 500 的独立超额与胜率。"""
    sess_idx = {d: i for i, d in enumerate(sessions)}
    buckets: dict[str, list[dict]] = {
        "positive_news": [],
        "negative_news": [],
        "event_candidates": [],
        "risk_watch": [],
        "risk_hard_action": [],
    }
    for row in signal_rows:
        d = row["trading_date"]
        sym = row["symbol"]
        if d not in sess_idx:
            continue
        i0 = sess_idx[d]
        if i0 == 0:
            continue
        d_prev = sessions[i0 - 1]
        p0 = adj_close_by_day.get((sym, d_prev))
        b0 = bench_close_by_day.get(d_prev)
        if not p0 or not b0:
            continue
        fwd = {}
        for h in (1, 3, 5):
            if i0 + h - 1 < len(sessions):
                dh = sessions[i0 + h - 1]
                ph = adj_close_by_day.get((sym, dh))
                bh = bench_close_by_day.get(dh)
                if ph and bh:
                    fwd[h] = (ph / p0 - 1.0) - (bh / b0 - 1.0)
        if not fwd:
            continue
        rec = {"date": d.isoformat(), "symbol": sym, "score": row.get("score", 0.0), "fwd": fwd}
        if row.get("kind") in buckets:
            buckets[row["kind"]].append(rec)

    summary = {}
    for k, items in buckets.items():
        stats = {"count": len(items)}
        for h in (1, 3, 5):
            vals = [x["fwd"][h] for x in items if h in x["fwd"]]
            if vals:
                stats[f"t{h}_mean_excess"] = round(float(np.mean(vals)), 5)
                if k in ("negative_news", "risk_watch", "risk_hard_action"):
                    # 负面/风险信号：跑输基准视为方向判断正确
                    stats[f"t{h}_hit_rate"] = round(float(np.mean([v < 0 for v in vals])), 4)
                else:
                    stats[f"t{h}_hit_rate"] = round(float(np.mean([v > 0 for v in vals])), 4)
            else:
                stats[f"t{h}_mean_excess"] = None
                stats[f"t{h}_hit_rate"] = None
        summary[k] = stats
    return summary


def run_ab_backtest(
    *,
    cache_dir: Path,
    out_dir: Path,
    llm_mode: str = "rule",
    weights: list[float] = (0.15,),
    start_override: date | None = None,
    end_override: date | None = None,
    max_llm_batches_per_day: int = 3,
    positive_news_scale: float = 0.20,
) -> dict:
    port = LocalCachedDataPort(cache_dir)
    cal_df = port.frames[CALENDAR]
    sessions = calendar_days(cal_df)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    start_d = start_override or date.fromisoformat(manifest.get("start_date", sessions[-21].isoformat()))
    end_d = end_override or date.fromisoformat(manifest.get("end_date", sessions[-1].isoformat()))
    bt_sessions = [d for d in sessions if start_d <= d <= end_d]
    if len(bt_sessions) < 2:
        raise RuntimeError(f"回测区间 {start_d}~{end_d} 内有效交易日不足 2 天")

    # 预建每日真实撮合行情索引 + 复权收盘价索引（用于新闻前瞻统计）
    bars_df = port.frames[BARS].copy()
    adj_df = port.frames[ADJUSTMENTS].copy()
    bench_df = port.frames[BENCHMARK].copy()
    bench_close_by_day: dict[date, float] = {}
    if not bench_df.empty:
        for _, r in bench_df.iterrows():
            if pd.notna(r.get("close")) and float(r["close"]) > 0:
                bench_close_by_day[r["trading_date"]] = float(r["close"])

    bars_by_day: dict[date, dict[str, dict[str, float]]] = {}
    raw_close_by_day: dict[date, dict[str, float]] = {}
    for _, r in bars_df.iterrows():
        td = r["trading_date"]
        sym = str(r["symbol"])
        o = float(r["open"]) if pd.notna(r.get("open")) else 0.0
        c = float(r["close"]) if pd.notna(r.get("close")) else 0.0
        pc = float(r["pre_close"]) if pd.notna(r.get("pre_close")) else 0.0
        vol = float(r["volume"]) if pd.notna(r.get("volume")) else 0.0
        bars_by_day.setdefault(td, {})[sym] = {"open": o, "close": c, "pre_close": pc, "volume": vol}
        if c > 0:
            raw_close_by_day.setdefault(td, {})[sym] = c

    adj_map: dict[tuple[str, date], float] = {}
    if not adj_df.empty:
        for _, r in adj_df.iterrows():
            if pd.notna(r.get("adjustment_factor")) and float(r["adjustment_factor"]) > 0:
                adj_map[(str(r["symbol"]), r["trading_date"])] = float(r["adjustment_factor"])
    adj_close_by_day: dict[tuple[str, date], float] = {}
    for td, cmap in raw_close_by_day.items():
        for sym, c in cmap.items():
            adj_close_by_day[(sym, td)] = c * adj_map.get((sym, td), 1.0)

    # 配置 LLM（rule=纯规则 0 token；cache=仅复用本地已缓存真实 LLM 0 token；env=真实 .env 模型 + 磁盘缓存）
    llm_client = None
    if llm_mode == "env":
        from verify_news_llm import make_client
        raw_llm = make_client()
        llm_client = DiskCachedLLMClient(raw_llm, out_dir / "llm_cache")
        print(f"已启用真实 .env 模型 + 磁盘缓存（目录：{out_dir / 'llm_cache'}，普通正向缩放={positive_news_scale:.2f}）")
    elif llm_mode == "cache":
        llm_client = DiskCachedLLMClient(None, out_dir / "llm_cache", verbose=False)
        print(f"已启用本地真实 LLM 缓存回放模式（--llm cache，0 token，目录：{out_dir / 'llm_cache'}，普通正向缩放={positive_news_scale:.2f}）")
    else:
        print(f"已启用纯规则新闻预演模式（--llm rule，0 token 消耗，普通正向缩放={positive_news_scale:.2f}）")

    # 初始化各对照组合：纯因子基线 + 各档新闻权重整合组
    arm_keys = ["pure_factor"] + [f"news_w{w:.2f}" for w in weights]
    arm_weights = {"pure_factor": None, **{f"news_w{w:.2f}": float(w) for w in weights}}
    portfolios = {k: SimPortfolio(k, INITIAL_CASH) for k in arm_keys}

    agent = Agent()
    prev_carryover_msg = ""
    news_signal_rows: list[dict] = []
    daily_diffs: list[dict] = []
    bench_navs = [1.0]
    first_idx = sessions.index(bt_sessions[0])
    b_base = bench_close_by_day.get(sessions[first_idx - 1]) if first_idx > 0 else bench_close_by_day.get(bt_sessions[0])
    b_base = b_base or 1.0

    print(f"开始本地同引擎 A/B 回测：{bt_sessions[0]} ~ {bt_sessions[-1]}（共 {len(bt_sessions)} 交易日，对比组：{', '.join(arm_keys)}）")
    t0 = clock_time.monotonic()

    for idx, td in enumerate(bt_sessions, 1):
        prev_td = sessions[sessions.index(td) - 1]
        data_cutoff = datetime.combine(td, dtime(0, 0), BEIJING)
        port.set_cutoff(prev_td)

        # 1) 每日只算一次共享的股池 + 市场状态 + 因子 + 20日ADV（严格保证各组底盘 100% 相同）
        panels: dict = {}

        def _load_fund(members):
            fdf, _, _ = fetch_csmar_fundamentals(port, members, data_cutoff, first_observed_at=data_cutoff)
            return fdf

        base_pool_res = build_classified_pool(
            port, td, data_cutoff,
            fundamentals_loader=_load_fund,
            include_high=True,
            benchmark_history_days=90,
            panels_out=panels,
        )
        eligible = base_pool_res["eligible"]
        current_date = panels["current_date"]
        idx_closes = _benchmark_close_series(panels.get("benchmark"))
        market_state = resolve_market_state(idx_closes, current_date)
        recent_days = [d for d in panels["sessions"] if d <= current_date][-POOL.history_days:]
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
            fundamentals=panels.get("fundamentals"),
            open_mat=open_mat,
            raw_closes=prev_closes,
            flow_ratio=flow_ratio, flow_stab=flow_stab,
            vol_days=STYLE.vol_days, annual_sessions=STYLE.annual_sessions,
        )
        overheat_5d = float((market_state.get("exec_params") or {}).get("overheat", 0.15))
        stock_risk = compute_stock_risk_controls(close_mat, high_mat, eligible, overheat_5d=overheat_5d)
        adv_20d = compute_adv_20d(amt_mat, eligible)

        # 纯因子评分（研究范围 W）
        factor_res_pure = score_universe(
            raw_factors, eligible, base_pool_res["daily_research_universe"],
            regime=market_state.get("regime"), industries=None, missing_policy="renormalize",
        )

        # 2) 每日运行一次正式新闻研究（含 10 日短窗 + 45 日长窗 + 跨日接力 + 1~3 日真实反馈）
        if llm_client is not None:
            llm_client.set_day(f"{idx:02d}/{len(bt_sessions)} {td}")
        daily_call_cap = int(max_llm_batches_per_day) if (llm_mode in ("env", "cache") and max_llm_batches_per_day > 0) else None
        news_study = run_course_news_study(
            client=port,
            llm=llm_client,
            securities_df=panels.get("securities"),
            bars=panels.get("bars"),
            adjustments=panels.get("adjustments"),
            benchmark=panels.get("benchmark"),
            sessions=panels["sessions"],
            trading_date=td,
            data_cutoff=data_cutoff,
            eligible=eligible,
            base_pool=base_pool_res["base_pool"],
            started_monotonic=clock_time.monotonic(),
            run_time=datetime.combine(td, dtime(6, 30), BEIJING),
            planning_message=prev_carryover_msg,
            max_model_calls=daily_call_cap,
        )
        # 构造次日跨日接力文本（模拟 Daily Exchange）
        cout = news_study.get("carryover_out") or {}
        prev_carryover_msg = (
            "```json\n" + json.dumps(cout, ensure_ascii=False, sort_keys=True) + "\n```"
            if cout else ""
        )

        # 记录独立新闻前瞻信号
        for sym, sc in (news_study.get("stock_news_map") or {}).items():
            if sc > 1e-6:
                news_signal_rows.append({"trading_date": td, "symbol": sym, "kind": "positive_news", "score": sc})
            elif sc < -1e-6:
                news_signal_rows.append({"trading_date": td, "symbol": sym, "kind": "negative_news", "score": sc})
        for sym in (news_study.get("event_candidates") or ()):
            news_signal_rows.append({"trading_date": td, "symbol": sym, "kind": "event_candidates", "score": (news_study.get("stock_news_map") or {}).get(sym, 0.0)})
        for sym, dec in (news_study.get("risk_decisions") or {}).items():
            act = dec.get("action", "NONE")
            if act == "WATCH":
                news_signal_rows.append({"trading_date": td, "symbol": sym, "kind": "risk_watch", "score": 0.0})
            elif act in ("CAP_POSITION", "NO_INCREASE", "EXIT_WHEN_SELLABLE"):
                news_signal_rows.append({"trading_date": td, "symbol": sym, "kind": "risk_hard_action", "score": 0.0})

        # 含事件候选 C 的股池与因子评分（W + C 共同打分）
        pool_res_news = (
            attach_event_candidates(dict(base_pool_res), news_study["event_candidates"])
            if news_study.get("event_candidates") else base_pool_res
        )
        factor_res_news = score_universe(
            raw_factors, eligible, pool_res_news["daily_research_universe"],
            regime=market_state.get("regime"), industries=None, missing_policy="renormalize",
        )

        # 3) 各对照组合分别走 initialize_execution（方案 B）并在当日真实开盘价撮合
        day_bars = bars_by_day.get(td, {})
        prev_day_closes = raw_close_by_day.get(prev_td, {})
        day_close_map = raw_close_by_day.get(td, {})

        day_targets_by_arm: dict[str, set[str]] = {}
        day_trades_by_arm: dict[str, dict] = {}
        for arm_key in arm_keys:
            w_news = arm_weights[arm_key]
            pf = portfolios[arm_key]
            pf.begin_day_t1_unlock()
            if w_news is None:
                plan = to_plan(
                    base_pool_res,
                    market_state=market_state,
                    factor_result=factor_res_pure,
                    news_study=None,
                    stock_risk=stock_risk,
                    adv_20d=adv_20d,
                    prev_closes=prev_closes,
                    news_weight=0.0,
                )
            else:
                plan = to_plan(
                    pool_res_news,
                    market_state=market_state,
                    factor_result=factor_res_news,
                    news_study=news_study,
                    stock_risk=stock_risk,
                    adv_20d=adv_20d,
                    prev_closes=prev_closes,
                    news_weight=w_news,
                    positive_news_scale=positive_news_scale,
                )

            init_ctx = pf.build_init_context(td, prev_day_closes)
            state = agent.initialize_execution(init_ctx, plan)
            trades = pf.execute_at_open(state.draft_target_weights, state.trading_enabled, day_bars)
            pf.close_day_mark(td, day_close_map, state.rebalance_mode, trades)
            day_targets_by_arm[arm_key] = set(state.draft_target_weights.keys())
            day_trades_by_arm[arm_key] = trades

        b_now = bench_close_by_day.get(td, b_base)
        bench_navs.append(b_now / b_base)

        # 记录主整合组（第一档权重）与纯因子基线的当日目标差异
        primary_news_arm = arm_keys[1] if len(arm_keys) > 1 else None
        if primary_news_arm:
            pure_set = day_targets_by_arm["pure_factor"]
            news_set = day_targets_by_arm[primary_news_arm]
            added = sorted(news_set - pure_set)
            dropped = sorted(pure_set - news_set)
            if added or dropped:
                nmap = news_study.get("stock_news_map") or {}
                rmap = news_study.get("risk_decisions") or {}
                daily_diffs.append({
                    "date": td.isoformat(),
                    "regime": market_state.get("regime"),
                    "added_by_news": [f"{s}({nmap.get(s, 0.0):+.2f})" for s in added],
                    "dropped_by_news": [f"{s}({nmap.get(s, 0.0):+.2f}/{rmap.get(s, {}).get('action', 'NONE')})" for s in dropped],
                    "event_candidates": list(news_study.get("event_candidates") or ()),
                })

        if llm_mode == "env" or idx % 5 == 0 or idx == len(bt_sessions):
            p_nav = portfolios["pure_factor"].nav_history[-1]
            n_nav = portfolios[primary_news_arm].nav_history[-1] if primary_news_arm else p_nav
            cache_info = f" | LLM缓存命中 {llm_client.hits}/{llm_client.hits + llm_client.misses}" if llm_client else ""
            print(f"  [{idx:02d}/{len(bt_sessions)}] {td} ({market_state.get('regime')}) | 纯因子={p_nav-1:+.2%} | {primary_news_arm}={n_nav-1:+.2%} | 基准={bench_navs[-1]-1:+.2%}{cache_info}", flush=True)

    # 汇总全部指标与新闻独立前瞻检验
    arm_metrics = {
        k: _compute_metrics(
            portfolios[k].nav_history,
            bench_navs,
            portfolios[k].total_turnover,
            portfolios[k].total_fees,
            portfolios[k].trade_count,
            INITIAL_CASH,
        )
        for k in arm_keys
    }
    news_forward = _evaluate_news_signals_forward(news_signal_rows, adj_close_by_day, bench_close_by_day, sessions)

    out_dir.mkdir(parents=True, exist_ok=True)
    # 导出逐日净值 CSV
    nav_rows = []
    for i, td in enumerate(bt_sessions):
        row = {"date": td.isoformat(), "csi500_nav": round(bench_navs[i + 1], 6)}
        for k in arm_keys:
            row[f"{k}_nav"] = round(portfolios[k].nav_history[i + 1], 6)
            row[f"{k}_exp"] = portfolios[k].daily_records[i]["exposure"]
        nav_rows.append(row)
    pd.DataFrame(nav_rows).to_csv(out_dir / "ab-daily-nav.csv", index=False)

    summary = {
        "generated_at": datetime.now(BEIJING).isoformat(),
        "llm_mode": llm_mode,
        "start_date": bt_sessions[0].isoformat(),
        "end_date": bt_sessions[-1].isoformat(),
        "sessions": len(bt_sessions),
        "elapsed_seconds": round(clock_time.monotonic() - t0, 1),
        "arm_metrics": arm_metrics,
        "news_forward_evaluation": news_forward,
        "daily_target_diffs": daily_diffs,
    }
    (out_dir / "ab-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成可读 Markdown 报告
    pure_m = arm_metrics["pure_factor"]
    mode_desc = (
        "真实 .env 大模型 + 磁盘缓存" if llm_mode == "env"
        else ("本地真实 LLM 磁盘缓存回放（0 token）" if llm_mode == "cache" else "纯规则基线预演（0 token）")
    )
    lines = [
        "# 本地同源学校数据：纯因子 vs 因子+新闻 A/B 回测报告",
        "",
        f"- **回放区间**：`{bt_sessions[0]}` 至 `{bt_sessions[-1]}`（共 **{len(bt_sessions)}** 个交易日）",
        f"- **新闻推理模式**：`{llm_mode}`（{mode_desc}；普通正向缩放 `{positive_news_scale:.2f}`，负向避雷/候选C `1.00`）",
        f"- **撮合口径**：¥1,000,000 初始资金，次日真实开盘价成交，T+1，100 股整手，涨跌停限制，滑点 0.15%，佣金 0.025%，卖出印花税 0.05%",
        "",
        "## 一、组合层控制变量 A/B 对比（核心验收：加入新闻是否拉低收益）",
        "",
        "| 策略组 | 累计收益 | 基准(中证500) | 相对基准超额 | 相对纯因子 Δ | 最大回撤 | 年化波动 | 双边换手 | 总手续费(元) | 交易笔数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in arm_keys:
        m = arm_metrics[k]
        delta = m["cum_ret"] - pure_m["cum_ret"]
        label = "纯因子基线 (news=0)" if k == "pure_factor" else f"因子 + 新闻 ({k})"
        lines.append(
            f"| {label} | {m['cum_ret']:+.2%} | {m['bench_ret']:+.2%} | {m['excess_ret']:+.2%} | "
            f"{delta:+.2%} | {m['max_dd']:.2%} | {m['vol_ann']:.2%} | {m['turnover_ratio']:.2f}x | "
            f"{m['total_fees']:.1f} | {m['trade_count']} |"
        )

    lines += [
        "",
        "## 二、新闻信号独立前瞻检验（T+1 / T+3 / T+5 相对中证 500 超额）",
        "",
        "| 信号类别 | 触发次数 | T+1 均超额 | T+1 方向胜率 | T+3 均超额 | T+3 方向胜率 | T+5 均超额 | T+5 方向胜率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels_zh = {
        "positive_news": "正向新闻 (score > 0)",
        "negative_news": "负向新闻 (score < 0)",
        "event_candidates": "事件候选池 C",
        "risk_watch": "风险观察 WATCH",
        "risk_hard_action": "硬风控 (CAP/NO_INC/EXIT)",
    }
    def _fpct(v): return "—" if v is None else f"{v:+.2%}"
    def _fhit(v): return "—" if v is None else f"{v:.1%}"
    for key, zh in labels_zh.items():
        st = news_forward[key]
        lines.append(
            f"| {zh} | {st['count']} | {_fpct(st['t1_mean_excess'])} | {_fhit(st['t1_hit_rate'])} | "
            f"{_fpct(st['t3_mean_excess'])} | {_fhit(st['t3_hit_rate'])} | "
            f"{_fpct(st['t5_mean_excess'])} | {_fhit(st['t5_hit_rate'])} |"
        )

    lines += [
        "",
        f"## 三、逐日新闻介入差异记录（共 {len(daily_diffs)} 天改变选股目标）",
        "",
    ]
    if not daily_diffs:
        lines.append("- 本区间内新闻未改变任何一天的目标持仓名单（与纯因子完全重合）。")
    else:
        lines += [
            "| 日期 | 市场态 | 新闻新增买入（新闻分） | 新闻替换/拦截（新闻分/风险） | 事件候选 C |",
            "|---|---|---|---|---|",
        ]
        for drow in daily_diffs:
            lines.append(
                f"| {drow['date']} | {drow['regime']} | {', '.join(drow['added_by_news']) or '—'} | "
                f"{', '.join(drow['dropped_by_news']) or '—'} | {', '.join(drow['event_candidates']) or '—'} |"
            )

    # 结论判定（若新闻总触发数为 0，明确警告而非误报通过）
    total_news_signals = sum(v["count"] for v in news_forward.values())
    best_news_k = max(arm_keys[1:], key=lambda k: arm_metrics[k]["cum_ret"]) if len(arm_keys) > 1 else "pure_factor"
    best_delta = arm_metrics[best_news_k]["cum_ret"] - pure_m["cum_ret"]
    best_dd_diff = arm_metrics[best_news_k]["max_dd"] - pure_m["max_dd"]
    if total_news_signals == 0:
        verdict = "⚠️ **无效对照（0 条新闻触发）**：本地缓存区间内新闻为空或未匹配任何有效事件，当前所有组别实质上都是纯因子基线；请先补齐新闻缓存后再对比！"
    elif best_delta >= -0.002:
        verdict = f"✅ **验证通过**：最优新闻整合组 `{best_news_k}` 相对纯因子收益差 `{best_delta:+.2%}`、最大回撤差 `{best_dd_diff:+.2%}`，未拉低收益。"
    else:
        verdict = f"⚠️ **提示偏弱**：当前区间最优新闻整合组 `{best_news_k}` 相对纯因子差 `{best_delta:+.2%}`，建议结合上表逐日差异核查是噪声打分还是权重偏大，可尝试更保守权重（如 `0.05` 或仅启用新闻硬风控）。"
    lines += ["", "## 四、验收结论", "", f"- {verdict}", ""]
    (out_dir / "ab-report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n✅ A/B 回测完成（耗时 {summary['elapsed_seconds']}s）！报告已生成：")
    print(f"   - {out_dir / 'ab-report.md'}")
    print(f"   - {out_dir / 'ab-daily-nav.csv'}")
    print(f"   - {out_dir / 'ab-summary.json'}")
    print(f"   {verdict}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="本地同源学校数据 A/B 回测（纯因子 vs 因子+新闻）。")
    parser.add_argument("--cache", default="data/local-backtest/latest", help="cache_local_backtest_data.py 生成的缓存目录")
    parser.add_argument("--out", default="output/local-backtest", help="回测报告与 LLM 缓存输出目录")
    parser.add_argument("--llm", choices=("rule", "cache", "env"), default="rule", help="rule=纯规则；cache=0 token 回放本地已缓存真实 LLM；env=调用 .env 真实大模型并自动缓存")
    parser.add_argument("--weights", default="0.15", help="逗号分隔的新闻权重列表，例如 0.15,0.10,0.05")
    parser.add_argument("--positive-scale", type=float, default=0.20, help="普通正向新闻折扣系数（默认 0.20 抑制报喜不报忧噪音；负向避雷与事件候选 C 保持 1.00）")
    parser.add_argument("--start", default=None, help="可选覆盖起始交易日 YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="可选覆盖结束交易日 YYYY-MM-DD")
    parser.add_argument("--max-llm-batches-per-day", type=int, default=3, help="env/cache 模式每日最多调用的 LLM 批次（每批24篇优先覆盖核心股池，默认3；设为0表示不限）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cache_dir = Path(args.cache)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    start_d = date.fromisoformat(args.start) if args.start else None
    end_d = date.fromisoformat(args.end) if args.end else None
    run_ab_backtest(
        cache_dir=cache_dir,
        out_dir=out_dir,
        llm_mode=args.llm,
        weights=weights,
        start_override=start_d,
        end_override=end_d,
        max_llm_batches_per_day=int(args.max_llm_batches_per_day),
        positive_news_scale=float(args.positive_scale),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
