"""用本地样例验证下载、断点复用和登录前停止；不连接研究服务器。"""

from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_data
import download_data
from research_common import BEIJING, ResearchError


class Result:
    def __init__(self, frame):
        self.frame = frame
        self.reads = 0

    def read_all(self):
        self.reads += 1
        if self.reads != 1:
            raise AssertionError("DataResult不能二次消费")
        return self.frame


class FakeData:
    def __init__(self):
        self.requests = []

    def query(self, request):
        self.requests.append(request)
        if request.resource_id == "reference.market.trading_calendar":
            return Result(pd.DataFrame([
                {"exchange": "SSE", "cal_date": date(2025, 1, day),
                 "is_open": "1", "pretrade_date": date(2024, 12, 31)}
                for day in (2, 3)
            ]))
        rows = []
        for day in (date(2025, 1, 2), date(2025, 1, 3)):
            if request.start_date <= day <= request.end_date:
                row = {"symbol": request.symbols[0], "trading_date": day,
                       "date_time": f"{day} 09:31:00", "open": 10., "high": 10.1,
                       "low": 9.9, "close": 10., "pre_close": 10., "volume": 100.,
                       "amount": 1000., "adjustment_factor": 1.}
                rows.append({key: row[key] for key in request.fields})
        return Result(pd.DataFrame(rows, columns=request.fields))


class FakeRemote:
    data_cutoff = datetime(2025, 1, 4, tzinfo=BEIJING)

    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class DownloadTests(TestCase):
    def run_download(self, root, kind="daily", extra=()):
        data = FakeData()
        args = ["download_data.py", kind, "--start", "2025-01-01", "--end", "2025-01-03", *extra]
        with patch.object(download_data, "ROOT", root), \
             patch.object(download_data, "settings", return_value={}), \
             patch.object(download_data, "preflight"), \
             patch.object(download_data, "connect", return_value=FakeRemote(data)), \
             patch("sys.argv", args), redirect_stdout(StringIO()):
            result = download_data.main()
        return result, data

    def test_three_symbols_and_resume(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            status, first = self.run_download(root)
            self.assertEqual(status, 0)
            self.assertEqual(len(first.requests), 4)  # 日历+三只股票
            metadata = list((root / "data/raw/daily").rglob("*.json"))
            self.assertEqual(len(metadata), 3)
            for file in metadata:
                record = json.loads(file.read_text())
                self.assertEqual(record["rows"], 2)
                self.assertEqual(record["missing_trading_dates"], [])
            status, second = self.run_download(root)
            self.assertEqual(status, 0)
            self.assertEqual(len(second.requests), 1)  # 复用行情，只查询日历

    def test_minutes_include_time_key_and_use_short_chunks(self):
        with TemporaryDirectory() as folder:
            status, data = self.run_download(Path(folder), "minutes", ["--chunk-days", "1"])
            self.assertEqual(status, 0)
            for request in data.requests[1:]:
                self.assertIn("date_time", request.fields)
                self.assertEqual(request.start_date, request.end_date)
                self.assertEqual(len(request.symbols), 1)

    def test_adjustment_resource_and_bad_minute_range(self):
        with TemporaryDirectory() as folder:
            status, data = self.run_download(Path(folder), "adjustments")
            self.assertEqual(status, 0)
            self.assertEqual(data.requests[1].resource_id, "market.stock.adjustment_factors")
        with patch("sys.argv", ["download_data.py", "minutes", "--start", "2025-01-01", "--chunk-days", "46"]), \
             patch.object(download_data, "connect") as login, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                download_data.main()
            login.assert_not_called()

    def test_network_timeout_stops_before_login(self):
        with patch("sys.argv", ["check_data.py"]), \
             patch.object(check_data, "settings", return_value={}), \
             patch.object(check_data, "preflight", side_effect=ResearchError("NETWORK_TIMEOUT")), \
             patch.object(check_data, "connect") as login, redirect_stdout(StringIO()) as output:
            self.assertEqual(check_data.main(), 1)
            login.assert_not_called()
            self.assertIn("NETWORK_TIMEOUT", output.getvalue())


if __name__ == "__main__":
    main()
