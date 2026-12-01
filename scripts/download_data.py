"""按股票和日期分片下载课程历史行情；默认股票池为三只盘中样例。"""

import argparse
from contextlib import ExitStack
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import re

from arena_sdk.data import DataRequest
from collect_all_samples import campus_connection
from research_common import (
    BEIJING, ROOT, ResearchError, settings, preflight, connect,
    explain_error, last_closed_date,
)


RESOURCES = {
    "daily": ("market.stock.daily_bars", ("symbol", "trading_date"),
              ("open", "high", "low", "close", "pre_close", "volume", "amount")),
    "adjustments": ("market.stock.adjustment_factors", ("symbol", "trading_date"),
                    ("adjustment_factor",)),
    "minutes": ("market.stock.minute_bars", ("symbol", "trading_date", "date_time"),
                ("open", "high", "low", "close", "volume", "amount")),
}


def chunks(start: date, end: date, size: int):
    while start <= end:
        stop = min(end, start + timedelta(days=size - 1))
        yield start, stop
        start = stop + timedelta(days=1)


def load_cached(csv: Path, meta: Path, identity: dict):
    if not csv.is_file() or not meta.is_file():
        return None
    try:
        record = json.loads(meta.read_text(encoding="utf-8"))
        digest = hashlib.sha256(csv.read_bytes()).hexdigest()
        if record.get("request") == identity and record.get("sha256") == digest:
            return record
    except (ValueError, OSError):
        pass
    return None


def validate(frame, keys, fields, symbol, start, end):
    if tuple(frame.columns) != fields or frame.duplicated(list(keys)).any():
        raise ResearchError("DATA_QUALITY_ERROR")
    if frame.empty:
        return
    if (not frame["symbol"].eq(symbol).all()
            or not frame["trading_date"].between(start, end).all()):
        raise ResearchError("DATA_QUALITY_ERROR")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=RESOURCES)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, help="省略时使用安全的已收盘截止日")
    parser.add_argument("--symbols", nargs="+", default=["000001", "600000", "600519"])
    parser.add_argument("--chunk-days", type=int, help="每片自然日数；分钟默认30且最多45")
    parser.add_argument("--refresh", action="store_true", help="重新下载已有分片；默认校验后复用")
    parser.add_argument("--interface",help="Mac校园网网卡，例如en0；不修改系统代理")
    args = parser.parse_args()
    size = args.chunk_days if args.chunk_days is not None else (30 if args.kind == "minutes" else 365)
    if size < 1 or (args.kind == "minutes" and size > 45):
        parser.error("分片天数应为正数，分钟线每片最多45天。")
    if any(not re.fullmatch(r"[0-9]{6}", s) for s in args.symbols):
        parser.error("股票代码应为六位数字。")
    if args.start < date(2000, 1, 1) or (args.kind == "minutes" and args.start < date(2025, 1, 1)):
        parser.error("日期早于课程支持范围；分钟线从2025-01-01起。")
    if args.end is not None and args.end < args.start:
        parser.error("结束日期不能早于开始日期。")

    resource, keys, values = RESOURCES[args.kind]
    fields = keys + values
    report = {"kind": args.kind, "created_at": datetime.now(BEIJING).isoformat(), "status": "STARTED", "files": []}
    output = ROOT / "output" / "data-downloads"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"{args.kind}.json"  # 每类只保留最近一次下载摘要；原始分片各自保留元数据。

    def save_report():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        config = settings()
        with ExitStack() as network:
            network.enter_context(campus_connection(args.interface,config.get('ARENA_BASE_URL','')))
            preflight(config)
            print("网络与证书检查通过，开始研究登录。", flush=True)
            remote=network.enter_context(connect(config))
            calendar = remote.data.query(DataRequest(
                resource_id="reference.market.trading_calendar",
                fields=("exchange", "cal_date", "is_open", "pretrade_date"),
            )).read_all()
            available = last_closed_date(calendar, remote.data_cutoff)
            end = args.end or available
            if end > available or args.start > end:
                raise ResearchError("INVALID_DATES")
            report.update(start_date=str(args.start), end_date=str(end),
                          data_cutoff=remote.data_cutoff.isoformat() if remote.data_cutoff else None)
            sessions = {r.cal_date for r in calendar.itertuples(index=False)
                        if r.exchange == "SSE" and str(r.is_open) == "1"}
            ranges = [(s, e) for s, e in chunks(args.start, end, size)
                      if any(s <= day <= e for day in sessions)]
            for symbol in dict.fromkeys(args.symbols):
                folder = ROOT / "data" / "raw" / args.kind / symbol
                folder.mkdir(parents=True, exist_ok=True)
                for start, stop in ranges:
                    csv = folder / f"{start}_{stop}.csv"
                    meta = csv.with_suffix(".json")
                    identity = {"resource_id": resource, "fields": list(fields), "symbol": symbol,
                                "start_date": str(start), "end_date": str(stop)}
                    cached = load_cached(csv, meta, identity)
                    if not args.refresh and cached and cached.get("rows", 0) > 0:
                        print(f"复用 {args.kind} {symbol} {start}—{stop}：{cached['rows']}行", flush=True)
                        report["files"].append({"path": str(csv.relative_to(ROOT)), "rows": cached["rows"], "reused": True})
                        save_report()
                        continue
                    frame = remote.data.query(DataRequest(
                        resource_id=resource, fields=fields, start_date=start,
                        end_date=stop, symbols=(symbol,),
                    )).read_all()
                    validate(frame, keys, fields, symbol, start, stop)
                    frame = frame.sort_values(list(keys))
                    temp = csv.with_suffix(".csv.part")
                    frame.to_csv(temp, index=False)
                    temp.replace(csv)
                    returned_days = set(frame["trading_date"])
                    record = {
                        "request": identity, "fetched_at": datetime.now(BEIJING).isoformat(),
                        "rows": len(frame), "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                        "first_date": str(min(returned_days)) if returned_days else None,
                        "last_date": str(max(returned_days)) if returned_days else None,
                        "missing_trading_dates": [str(day) for day in sorted(sessions - returned_days) if start <= day <= stop],
                    }
                    meta_temp = meta.with_suffix(".json.part")
                    meta_temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    meta_temp.replace(meta)
                    report["files"].append({"path": str(csv.relative_to(ROOT)), "rows": len(frame), "reused": False})
                    print(f"保存 {args.kind} {symbol} {start}—{stop}：{len(frame)}行", flush=True)
                    save_report()
        report["status"] = "FINISHED" if report["files"] and all(x["rows"] > 0 for x in report["files"]) else "NEEDS_REVIEW"
        save_report()
        print(f"下载状态：{report['status']}；报告：output/data-downloads/{report_path.name}")
        print("缺失日期可能与停牌/数据覆盖有关；请先检查每片JSON，不要直接据此交易。")
        return 0 if report["status"] == "FINISHED" else 1
    except Exception as exc:
        message = explain_error(exc)
        report.update(status="FAILED", error=message)
        save_report()
        print(f"下载未完成：{message}")
        print("已完成分片会保留，再次运行会校验并复用；没有自动重复登录。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
