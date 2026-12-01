"""全部类别取样的本地测试，不登录、不联网。"""

from datetime import date
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import Mock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from collect_all_samples import catalog, campus_connection, read_sample, periods


class Batches:
    def __init__(self, frames):
        self.frames = frames
        self.closed = False

    def __enter__(self):
        return iter(self.frames)

    def __exit__(self, *args):
        self.closed = True


class SamplesTest(unittest.TestCase):
    def test_catalog_includes_minutes_and_all_authorized_categories(self):
        resources, unavailable, _ = catalog()
        self.assertEqual(len(resources), 18)
        minute = next(x for x in resources if x['resource_id'] == 'market.stock.minute_bars')
        self.assertIn('date_time', minute['keys'])
        self.assertEqual(len(minute['fields']), 9)
        self.assertEqual(len(unavailable), 8)
        for spec in resources:
            self.assertTrue(set(spec['keys']) <= {f['name'] for f in spec['fields']})

    def test_sample_is_bounded_and_stream_closed(self):
        spec = next(x for x in catalog()[0] if x['resource_id'] == 'market.stock.adjustment_factors')
        frame = pd.DataFrame({'symbol': ['000001'] * 5,
                              'trading_date': [date(2026, 11, d) for d in range(2, 7)],
                              'adjustment_factor': [1.0] * 5})
        batches = Batches([frame])
        remote = Mock()
        remote.data.query.return_value.iter_batches.return_value = batches
        result, request = read_sample(remote, spec, date(2026, 11, 2), date(2026, 11, 6), ('000001',), 2)
        self.assertEqual(len(result), 2)
        self.assertTrue(batches.closed)
        self.assertEqual(request['symbols'], ['000001'])
        self.assertEqual(tuple(result.columns), tuple(f['name'] for f in spec['fields']))

    def test_periods_do_not_use_future_or_overlong_minute_ranges(self):
        end = date(2026, 11, 13)
        for spec in catalog()[0]:
            for start, stop in periods(spec, end):
                if start is not None:
                    self.assertLessEqual(start, stop)
                    self.assertLessEqual(stop, end)
                    if spec['resource_id'] == 'market.stock.minute_bars':
                        self.assertLessEqual((stop - start).days, 44)

    def test_binding_is_only_for_course_server_and_is_restored(self):
        original = Mock(return_value='other-connection')
        sock = Mock()
        with patch('collect_all_samples.sys.platform', 'darwin'), \
             patch('collect_all_samples.socket.if_nametoindex', return_value=4), \
             patch('collect_all_samples.socket.socket', return_value=sock), \
             patch('collect_all_samples.socket.create_connection', original):
            with campus_connection('en0', 'https://10.13.66.1:18448'):
                self.assertIs(socket.create_connection(('10.13.66.1', 18448), 12), sock)
                self.assertEqual(socket.create_connection(('example.com', 443), 3), 'other-connection')
                sock.setsockopt.assert_called_once_with(socket.IPPROTO_IP, 25, 4)
                sock.connect.assert_called_once_with(('10.13.66.1', 18448))
                original.assert_called_once_with(('example.com', 443), 3, source_address=None)
            self.assertIs(socket.create_connection, original)


if __name__ == '__main__':
    unittest.main()
