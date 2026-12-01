"""填写私人 .env 后，手动验证研究取数；只保存行情，不输出凭据。"""

import argparse
from datetime import timedelta
import json
import re

from arena_sdk.data import DataRequest
from research_common import ROOT, settings, preflight, connect, explain_error, last_closed_date


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="600000", help="六位股票代码")
    parser.add_argument("--days", type=int, default=7, help="查询自然日数：1—45")
    parser.add_argument("--minutes", action="store_true", help="取分钟线，默认取日线")
    parser.add_argument("--check-only", action="store_true", help="只检查网络与证书，不登录、不取数")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{6}", args.symbol) or not 1 <= args.days <= 45:
        parser.error("股票代码应为六位数字，days 应为 1—45。")

    try:
        values = settings()
        preflight(values)
        print("研究服务器网络与课程证书检查通过；尚未登录。")
        if args.check_only:
            return 0
        with connect(values) as remote:
            calendar = remote.data.query(DataRequest(
                resource_id="reference.market.trading_calendar",
                fields=("exchange", "cal_date", "is_open", "pretrade_date"),
            )).read_all()
            end = last_closed_date(calendar, remote.data_cutoff)
            start = end - timedelta(days=args.days - 1)
            resource = "market.stock.minute_bars" if args.minutes else "market.stock.daily_bars"
            keys = ("symbol", "trading_date", "date_time") if args.minutes else ("symbol", "trading_date")
            fields = keys + ("open", "high", "low", "close", "volume", "amount")
            frame = remote.data.query(DataRequest(
                resource_id=resource, fields=fields, start_date=start,
                end_date=end, symbols=(args.symbol,),
            )).read_all()
        if frame.empty:
            print("请求成功但返回零行，请核对股票和日期覆盖；不视为取数验证通过。")
            return 1
        out = ROOT / "data" / "smoke"
        out.mkdir(parents=True, exist_ok=True)
        name = f"{'minutes' if args.minutes else 'daily'}-{args.symbol}-{start}-{end}"
        frame.to_csv(out / f"{name}.csv", index=False)
        metadata = {
            "resource_id": resource, "fields": fields, "symbol": args.symbol,
            "start_date": str(start), "end_date": str(end), "rows": len(frame),
            "returned_start_date": str(frame["trading_date"].min()),
            "returned_end_date": str(frame["trading_date"].max()),
        }
        (out / f"{name}.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"取数成功：{len(frame)} 行，已保存到 data/smoke/。")
        print("请继续核对返回日期是否完整；请求成功不代表区间内每一天都有数据。")
        return 0
    except Exception as exc:
        print(f"取数未通过：{explain_error(exc)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
