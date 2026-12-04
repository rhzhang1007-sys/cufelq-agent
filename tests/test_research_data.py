"""验证研究连接预检与登录前停止；不连接研究服务器。"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_data
from research_common import ResearchError


class ResearchPreflightTests(TestCase):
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
