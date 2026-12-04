# -*- coding: utf-8 -*-
"""第 1 步（校园网、关代理）：把指定区间的学校研究库数据一次性缓存到本地 data/local-backtest/。

后续运行 scripts/run_local_news_ab_backtest.py 时完全离线读取本地缓存，
不再需要连接校园网，彻底避免“连学校关代理 vs 连外部 LLM 开代理”的网络冲突。

示例：
    .venv/bin/python scripts/cache_local_backtest_data.py --start 2026-11-02 --end 2026-11-30
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
import time

import pandas as pd
from arena_sdk.data import DataRequest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from research_common import BEIJING, ResearchError, connect, error_code, preflight, settings
from submission.factors import (
    BALANCE_FIELDS,
    BALANCE_RESOURCE,
    CASHFLOW_FIELDS,
    CASHFLOW_RESOURCE,
    INCOME_FIELDS,
    INCOME_RESOURCE,
)
from submission.news import fetch_course_news
from submission.stock_pool import (
    ADJUSTMENTS,
    BARS,
    BENCHMARK,
    CALENDAR,
    CSI500,
    FLOW,
    SECURITIES,
    UNIVERSE,
    calendar_days,
)


def _recent_quarter_ends(as_of: date, count: int = 8) -> list[date]:
    quarters: list[date] = []
    for y in range(as_of.year, as_of.year - 4, -1):
        for m, d in ((12, 31), (9, 30), (6, 30), (3, 31)):
            q = date(y, m, d)
            if q <= as_of:
                quarters.append(q)
                if len(quarters) >= count:
                    return quarters
    return quarters


def _month_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        if cur.month == 12:
            nxt = date(cur.year + 1, 1, 1) - timedelta(days=1)
        else:
            nxt = date(cur.year, cur.month + 1, 1) - timedelta(days=1)
        chunks.append((cur, min(nxt, end)))
        cur = min(nxt, end) + timedelta(days=1)
    return chunks


def _query_df(client, resource: str, fields: tuple[str, ...], start: date | None = None, end: date | None = None, symbols=None) -> pd.DataFrame:
    req = DataRequest(
        resource_id=resource,
        fields=fields,
        start_date=start,
        end_date=end,
        symbols=None if symbols is None else tuple(symbols),
    )
    res = client.query(req)
    frames = list(res.iter_batches()) if hasattr(res, "iter_batches") else [res.read_all()]
    if not frames:
        return pd.DataFrame(columns=list(fields))
    return pd.concat(frames, ignore_index=True)


def _query_batched_monthly(
    client,
    resource: str,
    fields: tuple[str, ...],
    start: date,
    end: date,
    symbols: list[str],
    *,
    batch_size: int = 80,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    chunks = _month_chunks(start, end)
    for c_start, c_end in chunks:
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i : i + batch_size]
            df = _query_df(client, resource, fields, start=c_start, end=c_end, symbols=batch)
            if not df.empty:
                parts.append(df)
    if not parts:
        return pd.DataFrame(columns=list(fields))
    return pd.concat(parts, ignore_index=True)


def _save_csv(df: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return len(df)


def parse_args():
    parser = argparse.ArgumentParser(description="缓存学校研究库历史行情、财报与东方财富新闻，供本地离线 A/B 回测。")
    parser.add_argument("--start", default="2026-11-02", help="回放起始交易日 YYYY-MM-DD（默认 2026-11-02）")
    parser.add_argument("--end", default="2026-11-30", help="回放结束交易日 YYYY-MM-DD（默认 2026-11-30）")
    parser.add_argument("--out", default="data/local-backtest/latest", help="本地缓存输出目录")
    parser.add_argument("--news-lookback-days", type=int, default=75, help="起始日前多拉取多少自然日新闻（覆盖 45 交易日长窗口，默认 75）")
    parser.add_argument("--skip-existing-news", action="store_true", default=True, help="已存在的单日新闻缓存自动跳过（默认开启）")
    parser.add_argument("--force-refresh-news", action="store_true", help="强制重新拉取所有单日新闻")
    parser.add_argument("--skip-market-if-exists", action="store_true", help="若行情 CSV 已存在则跳过，仅补齐 CSMAR 与新闻")
    parser.add_argument("--reconnect-every", type=int, default=15, help="每拉取多少天新闻自动重连一次研究会话，防止短令牌过期（默认 15）")
    parser.add_argument("--full-body-lookback-days", type=int, default=20, help="起始日前多少自然日内拉取新闻正文（更早的长窗口仅拉标题以提速，默认 20）")
    return parser.parse_args()


def _is_valid_cached_news(path: Path, need_body: bool) -> tuple[bool, int, bool]:
    """检查已有单日缓存是否有效。

    - DATA_NOT_AVAILABLE 表示学校库当日确实无新闻（如 2026-10-01 之前），视为有效空缓存，不再重复拉取；
    - DATA_STREAM_INTERRUPTED / DATA_ACCESS_DENIED / TIMEOUT 等属于连接中断或会话过期，必须重拉；
    - 若当日已因 >5MB 降级为标题缓存（DEGRADED_TO_HEADLINES / DEGRADED_TO_MIN_HEADLINES），视为有效不再重拉。
    """
    if not path.is_file():
        return False, 0, False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        issue = str(payload.get("issue") or "")
        cnt = int(payload.get("count", len(payload.get("records") or [])))
        body_ok = bool(payload.get("body_complete", False))
        if cnt == 0:
            if "DATA_NOT_AVAILABLE" in issue:
                return True, 0, False
            if any(tok in issue for tok in ("DENIED", "INTERRUPTED", "FAILED", "UNAVAILABLE", "TIMEOUT", "ERROR")):
                return False, 0, False
        if need_body and cnt > 0 and not body_ok:
            if not any(tok in issue for tok in ("TOO_LARGE", "TIER3", "DEGRADED_TO_HEADLINES", "DEGRADED_TO_MIN_HEADLINES")):
                return False, 0, False
        return True, cnt, body_ok
    except Exception:
        return False, 0, False


def _frame_to_records(df: pd.DataFrame, day: date) -> list[dict]:
    recs: list[dict] = []
    if df is None or df.empty:
        return recs
    day_iso = day.isoformat()
    for rec in df.to_dict("records"):
        doc_id = str(rec.get("document_id") or "").strip()
        title = str(rec.get("title") or "").strip()
        if not doc_id or not title:
            continue
        pub_raw = rec.get("published_date")
        pub_str = str(pd.Timestamp(pub_raw).date()) if pub_raw is not None and not pd.isna(pub_raw) else day_iso
        raw_url = rec.get("url")
        url = "" if raw_url is None or (isinstance(raw_url, float) and pd.isna(raw_url)) else str(raw_url)
        raw_content = rec.get("content")
        content = "" if raw_content is None or (isinstance(raw_content, float) and pd.isna(raw_content)) else str(raw_content)
        recs.append({
            "published_date": pub_str,
            "document_id": doc_id,
            "title": title,
            "url": url,
            "content": content,
        })
    return recs


class _NewsSessionPool:
    """管理学校研究会话：遇 DATA_STREAM_INTERRUPTED / DATA_ACCESS_DENIED 立即重建。

    arena_remote 在单次响应超过 5MB 上限时会调用 self.close() 关闭当前会话并抛出
    DATA_STREAM_INTERRUPTED，若继续复用同一 session 会导致后续所有降级重试与后续日期全部失败。
    """

    def __init__(self, cfg, *, rotate_every: int = 15, timeout_seconds: int = 45):
        self.cfg = cfg
        self.rotate_every = max(1, int(rotate_every))
        self.timeout_seconds = timeout_seconds
        self._ctx = None
        self._remote = None
        self._used = 0
        self.session_count = 0

    def get(self):
        if self._remote is None or self._used >= self.rotate_every:
            self.reset()
        self._used += 1
        return self._remote

    def reset(self):
        self.close()
        self._ctx = connect(self.cfg, timeout_seconds=self.timeout_seconds)
        self._remote = self._ctx.__enter__()
        self._used = 0
        self.session_count += 1
        return self._remote

    def close(self):
        if self._ctx is not None:
            try:
                self._ctx.__exit__(None, None, None)
            except Exception:
                pass
        self._ctx = None
        self._remote = None
        self._used = 0


def _fetch_day_resilient(pool: _NewsSessionPool, day: date, *, need_body: bool) -> tuple[list[dict], bool, str, bool]:
    """带自动重连的四级降级单日新闻取数，彻底隔离 >5MB 响应导致的断链污染。"""
    day_iso = day.isoformat()
    news_res = "text.news.eastmoney_articles"

    if not need_body:
        tiers = [
            (("published_date", "document_id", "title", "url"), False, "LONG_WINDOW_HEADERS_ONLY"),
            (("published_date", "document_id", "title"), False, "LONG_WINDOW_MIN_HEADERS_ONLY"),
        ]
    else:
        tiers = [
            (("published_date", "document_id", "title", "url", "content"), True, ""),
            (("published_date", "document_id", "title", "content"), True, f"NEWS_FULL_FIELDS_TOO_LARGE_USED_MINIMAL_BODY:{day_iso}"),
            (("published_date", "document_id", "title", "url"), False, f"NEWS_BODY_SIZE_EXCEEDED_DEGRADED_TO_HEADLINES:{day_iso}"),
            (("published_date", "document_id", "title"), False, f"NEWS_BODY_SIZE_EXCEEDED_DEGRADED_TO_MIN_HEADLINES:{day_iso}"),
        ]

    last_code = "UNKNOWN"
    for fields, is_body, ok_issue in tiers:
        remote = pool.get()
        try:
            df = _query_df(remote.data, news_res, fields, start=day, end=day)
            return _frame_to_records(df, day), is_body, ok_issue, False
        except Exception as exc:
            code = error_code(exc)
            last_code = code
            if code == "DATA_NOT_AVAILABLE":
                return [], False, f"NEWS_DAY_EMPTY:{day_iso}:DATA_NOT_AVAILABLE", False
            # arena_remote 在 DATA_STREAM_INTERRUPTED / DATA_ACCESS_DENIED / DATA_SERVICE_UNAVAILABLE
            # 时会自动关闭当前 session，必须立刻销毁并重建新连接后再尝试下一降级档位
            pool.reset()
            if code == "DATA_ACCESS_DENIED":
                # 令牌过期而非体量超限：用新会话重试同一档位一次
                try:
                    df = _query_df(pool.get().data, news_res, fields, start=day, end=day)
                    return _frame_to_records(df, day), is_body, ok_issue, False
                except Exception as exc2:
                    code2 = error_code(exc2)
                    last_code = code2
                    if code2 == "DATA_NOT_AVAILABLE":
                        return [], False, f"NEWS_DAY_EMPTY:{day_iso}:DATA_NOT_AVAILABLE", False
                    pool.reset()

    return [], False, f"NEWS_DAY_UNAVAILABLE:{day_iso}:{last_code}", True


def main() -> int:
    args = parse_args()
    start_date = date.fromisoformat(args.start)
    end_date = date.fromisoformat(args.end)
    if end_date < start_date:
        raise SystemExit("ERROR: --end 不能早于 --start")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    news_dir = out_dir / "news"
    news_dir.mkdir(parents=True, exist_ok=True)

    cfg = settings()
    preflight(cfg)
    t0 = clock_time.monotonic() if "clock_time" in globals() else time.monotonic()

    # ---- 会话 1：交易日历、指数、成分、证券主表、行情、复权、资金流 ----
    cal_path = out_dir / "trading_calendar.csv"
    bench_path = out_dir / "index_daily_bars.csv"
    uni_path = out_dir / "index_universe_daily.csv"
    sec_path = out_dir / "securities.csv"
    bars_path = out_dir / "daily_bars.csv"
    adj_path = out_dir / "adjustment_factors.csv"
    flow_path = out_dir / "moneyflow_daily.csv"

    market_ready = args.skip_market_if_exists and all(
        p.is_file() and p.stat().st_size > 100
        for p in (cal_path, bench_path, uni_path, sec_path, bars_path, adj_path, flow_path)
    )

    if market_ready:
        cal_df = pd.read_csv(cal_path)
        uni_df = pd.read_csv(uni_path, dtype={"symbol": str})
        sessions = calendar_days(cal_df)
        bt_sessions = [d for d in sessions if start_date <= d <= end_date]
        first_idx = sessions.index(bt_sessions[0])
        warmup_start = sessions[max(0, first_idx - 155)]
        csi_rows = uni_df[uni_df["is_csi500"].astype(str).isin(("1", "1.0", "True", "true"))]
        all_symbols = sorted(set(csi_rows["symbol"].astype(str).str.zfill(6)))
        print(f"[1/8 ~ 6/8] 复用已有完整行情/成分/复权/资金流缓存（{len(all_symbols)} 只标的，{len(bt_sessions)} 交易日）")
    else:
        with connect(cfg, timeout_seconds=45) as remote:
            cutoff = getattr(remote, "data_cutoff", None)
            print(f"[1/8] 已连接学校研究库，data_cutoff={cutoff}，开始缓存 {start_date} ~ {end_date} ...")

            cal_df = _query_df(remote.data, CALENDAR, ("exchange", "cal_date", "is_open"))
            print(f"[1/8] 交易日历已缓存：{_save_csv(cal_df, cal_path)} 行")

            sessions = calendar_days(cal_df)
            bt_sessions = [d for d in sessions if start_date <= d <= end_date]
            if not bt_sessions:
                raise SystemExit(f"ERROR: {start_date}~{end_date} 区间内没有有效交易日")
            first_idx = sessions.index(bt_sessions[0])
            warmup_start = sessions[max(0, first_idx - 155)]
            universe_start = warmup_start - timedelta(days=95)
            print(f"      回放交易日共 {len(bt_sessions)} 天（{bt_sessions[0]} ~ {bt_sessions[-1]}）；暖机起点 {warmup_start}")

            bench_df = _query_df(
                remote.data, BENCHMARK, ("symbol", "trading_date", "open", "high", "low", "close", "pre_close"),
                start=warmup_start - timedelta(days=40), end=end_date, symbols=(CSI500,),
            )
            print(f"[2/8] 中证 500 指数日线已缓存：{_save_csv(bench_df, bench_path)} 行")

            parts = []
            for c_s, c_e in _month_chunks(universe_start, end_date):
                df = _query_df(remote.data, UNIVERSE, ("symbol", "trading_date", "is_csi500"), start=c_s, end=c_e)
                if not df.empty:
                    parts.append(df)
            uni_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["symbol", "trading_date", "is_csi500"])
            print(f"[3/8] 中证 500 成分快照已缓存：{_save_csv(uni_df, uni_path)} 行")

            csi_rows = uni_df[uni_df["is_csi500"].astype(str).isin(("1", "1.0", "True", "true"))]
            all_symbols = sorted(set(csi_rows["symbol"].astype(str).str.zfill(6)))
            print(f"      区间涉及中证 500 成分股共 {len(all_symbols)} 只")

            parts = []
            for i in range(0, len(all_symbols), 120):
                batch = all_symbols[i : i + 120]
                df = _query_df(remote.data, SECURITIES, ("symbol", "name", "listing_start_date", "listing_end_date"), symbols=batch)
                if not df.empty:
                    parts.append(df)
            sec_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["symbol", "name", "listing_start_date", "listing_end_date"])
            print(f"[4/8] 证券主表已缓存：{_save_csv(sec_df, sec_path)} 行")

            bars_df = _query_batched_monthly(
                remote.data, BARS,
                ("symbol", "trading_date", "open", "high", "low", "close", "pre_close", "volume", "amount"),
                warmup_start, end_date, all_symbols, batch_size=80,
            )
            print(f"[5/8] 个股日线行情已缓存：{_save_csv(bars_df, bars_path)} 行")

            adj_df = _query_batched_monthly(
                remote.data, ADJUSTMENTS, ("symbol", "trading_date", "adjustment_factor"),
                warmup_start, end_date, all_symbols, batch_size=100,
            )
            n_adj = _save_csv(adj_df, adj_path)
            flow_df = _query_batched_monthly(
                remote.data, FLOW, ("symbol", "trading_date", "net_mf_amount"),
                warmup_start, end_date, all_symbols, batch_size=100,
            )
            n_flow = _save_csv(flow_df, flow_path)
            print(f"[6/8] 复权因子 ({n_adj} 行) 与资金流 ({n_flow} 行) 已缓存")

    # ---- 会话 2：独立新会话拉取 CSMAR 三表（避免长会话令牌过期导致 0 行）----
    bal_path, inc_path, cf_path = out_dir / "csmar_balance.csv", out_dir / "csmar_income.csv", out_dir / "csmar_cashflow.csv"
    csmar_ok = (
        args.skip_market_if_exists
        and all(p.is_file() and p.stat().st_size > 100_000 for p in (bal_path, inc_path, cf_path))
    )
    if csmar_ok:
        print("[7/8] 复用已有完整 CSMAR 三表缓存")
    else:
        print("[7/8] 正在使用新会话拉取 CSMAR 合并 A 表三表...")
        quarters = _recent_quarter_ends(end_date, count=8)
        with connect(cfg, timeout_seconds=45) as remote:
            for label, res_id, flds, path in (
                ("资产负债表", BALANCE_RESOURCE, BALANCE_FIELDS, bal_path),
                ("利润表", INCOME_RESOURCE, INCOME_FIELDS, inc_path),
                ("现金流量表", CASHFLOW_RESOURCE, CASHFLOW_FIELDS, cf_path),
            ):
                q_parts = []
                for q in quarters:
                    try:
                        df = _query_df(remote.data, res_id, flds, start=q, end=q)
                        if not df.empty:
                            q_parts.append(df)
                    except Exception as exc:
                        print(f"      警告：CSMAR {label} {q} 拉取异常 ({error_code(exc)})")
                full = pd.concat(q_parts, ignore_index=True) if q_parts else pd.DataFrame(columns=list(flds))
                print(f"[7/8] CSMAR {label} 已缓存：{_save_csv(full, path)} 行")

    # ---- 会话 3+：分段新会话逐日拉取东方财富新闻（每 N 天自动续连，杜绝令牌过期 DATA_ACCESS_DENIED）----
    news_start = start_date - timedelta(days=int(args.news_lookback_days))
    body_start = start_date - timedelta(days=int(args.full_body_lookback_days))
    all_news_days: list[date] = []
    cur = news_start
    while cur <= end_date:
        all_news_days.append(cur)
        cur += timedelta(days=1)

    total_days = len(all_news_days)
    print(f"[8/8] 开始逐日缓存东方财富新闻：{news_start} ~ {end_date}（共 {total_days} 天；{body_start} 起拉全文，此前仅拉标题；每 {args.reconnect_every} 天自动续连）...")

    cached_days = 0
    fetched_days = 0
    degraded_days: list[str] = []
    failed_days: list[str] = []
    total_articles = 0

    pending_days: list[date] = []
    for d in all_news_days:
        day_str = d.isoformat()
        day_file = news_dir / f"{day_str}.json"
        need_body = d >= body_start
        if not args.force_refresh_news:
            ok, cnt, body_ok = _is_valid_cached_news(day_file, need_body=need_body)
            if ok:
                total_articles += cnt
                if not body_ok:
                    degraded_days.append(day_str)
                cached_days += 1
                continue
        pending_days.append(d)

    print(f"      已复用有效缓存 {cached_days} 天，本次仅需补拉 {len(pending_days)} 天...")
    pool = _NewsSessionPool(cfg, rotate_every=int(args.reconnect_every), timeout_seconds=45)
    done_count = cached_days
    try:
        for idx, d in enumerate(pending_days, start=1):
            done_count += 1
            day_str = d.isoformat()
            day_file = news_dir / f"{day_str}.json"
            need_body = d >= body_start

            recs, body_ok, meta_issue, failed = _fetch_day_resilient(pool, d, need_body=need_body)

            payload = {
                "date": day_str,
                "body_complete": body_ok,
                "body_degraded": not body_ok,
                "issue": meta_issue,
                "count": len(recs),
                "records": recs,
            }
            day_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            total_articles += len(recs)
            fetched_days += 1
            if not body_ok:
                degraded_days.append(day_str)
            if failed:
                failed_days.append(day_str)
            if idx % 5 == 0 or idx == len(pending_days) or failed or (need_body and not body_ok):
                tag = f"，FAILED:{meta_issue}" if failed else (f"，降级:{meta_issue.split(':')[0]}" if (need_body and not body_ok and meta_issue) else "")
                print(f"      新闻进度 {done_count}/{total_days}（补拉 {idx}/{len(pending_days)} | {day_str}：{len(recs)} 篇，body_ok={body_ok}{tag}）")
    finally:
        pool.close()

    manifest = {
        "cached_at": datetime.now(BEIJING).isoformat(),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "backtest_sessions": [d.isoformat() for d in bt_sessions],
        "warmup_start": warmup_start.isoformat(),
        "news_start": news_start.isoformat(),
        "body_start": body_start.isoformat(),
        "symbol_count": len(all_symbols),
        "news_total_days": total_days,
        "news_reused_days": cached_days,
        "news_fetched_days": fetched_days,
        "news_total_articles": total_articles,
        "news_body_degraded_days": degraded_days,
        "news_failed_days": failed_days,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if total_articles == 0:
        print(f"\n⚠️ 警告：本次缓存新闻总数为 0 篇（失败日 {len(failed_days)} 天），请检查上方错误码（例如是否被限流或权限不足）！")
    else:
        print(f"\n✅ 本地离线缓存完成！目录：{out_dir}")
    print(f"   交易日：{len(bt_sessions)} 天 | 标的：{len(all_symbols)} 只 | 新闻：{total_articles} 篇（复用 {cached_days} 天，新拉 {fetched_days} 天，失败 {len(failed_days)} 天）| 耗时：{manifest['elapsed_seconds']}s")
    print("   下一步（无需校园网，可按需开代理）：")
    print(f"   .venv/bin/python scripts/run_local_news_ab_backtest.py --cache {args.out} --llm rule --weights 0.15,0.10,0.05")
    print(f"   .venv/bin/python scripts/run_local_news_ab_backtest.py --cache {args.out} --llm env --weights 0.15,0.10,0.05")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ResearchError as exc:
        print(f"拉取失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:
        print(f"拉取异常：{error_code(exc)} ({type(exc).__name__}: {exc})", file=sys.stderr)
        raise SystemExit(1)
