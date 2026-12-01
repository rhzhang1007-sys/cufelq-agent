"""聚宽接入文件不得把一个研究截止日的结果回填到别日。全部为虚构样本。"""

from datetime import date
import importlib
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'submission')]
from export_news_snapshot import build_snapshot, joinquant_symbol
from news import baseline_event

with patch.dict(sys.modules, {'jqdata': ModuleType('jqdata')}):
    smoke = importlib.import_module('joinquant_news_smoke')


class NewsSnapshotBoundaryTest(unittest.TestCase):
    def fixture(self):
        company = {'symbol': '600001', 'name': '示例股份'}
        article = {'document_id': 'fictional', 'published_date': '2026-11-10',
                   'title': '示例股份新签合同，占上年营收20%'}
        model = {'real_model_response_received': True, 'raw_model_content': {
            'events': [baseline_event(article, company)], 'reviewed_document_ids': ['fictional']}}
        return (model, {'as_of': '2026-11-12', 'records': [article]}, [company],
                ['2026-11-10', '2026-11-11', '2026-11-12'],
                {('600001', '2026-11-11'): {'pre_close': 100, 'close': 103}},
                {'2026-11-11': {'pre_close': 100, 'close': 100}})

    def test_saved_cutoff_cannot_be_relabelled(self):
        with self.assertRaisesRegex(ValueError, 'CUTOFF_MISMATCH'):
            build_snapshot(*self.fixture(), date(2026, 11, 11))

    def test_feedback_excludes_today_and_later(self):
        args = self.fixture()
        before = build_snapshot(*args, date(2026, 11, 12))
        args[4][('600001', '2026-11-12')] = {'pre_close': 103, 'close': 1}
        after = build_snapshot(*args, date(2026, 11, 12))
        self.assertEqual(before['rows'], after['rows'])
        self.assertEqual(before['rows'][0]['feedback_sessions'], ['2026-11-11'])
        self.assertFalse(before['allow_trading'])
        self.assertFalse(before['full_market_coverage'])
        self.assertFalse(before['candidate_selection_computed'])

    def test_reader_neither_backfills_nor_forward_fills_snapshot(self):
        snapshot = build_snapshot(*self.fixture(), date(2026, 11, 12))
        self.assertEqual(smoke.news_rows_for_day(snapshot, '2026-11-11'), [])
        self.assertEqual(smoke.news_rows_for_day(snapshot, '2026-11-13'), [])
        self.assertEqual(len(smoke.news_rows_for_day(snapshot, '2026-11-12')), 1)

    def test_reader_rejects_percent_scale_and_future_feedback(self):
        snapshot = build_snapshot(*self.fixture(), date(2026, 11, 12))
        snapshot['rows'][0]['news_score'] = 50
        with self.assertRaisesRegex(ValueError, r'\[-1,1\]'):
            smoke.news_rows_for_day(snapshot, '2026-11-12')
        snapshot['rows'][0]['news_score'] = 0.5
        snapshot['rows'][0]['feedback_sessions'] = ['2026-11-12']
        with self.assertRaisesRegex(ValueError, '以前'):
            smoke.news_rows_for_day(snapshot, '2026-11-12')

    def test_exchange_is_not_guessed_for_unsupported_symbols(self):
        self.assertEqual(joinquant_symbol('002558'), '002558.XSHE')
        self.assertEqual(joinquant_symbol('688001'), '688001.XSHG')
        with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_EXCHANGE'):
            joinquant_symbol('920001')


if __name__ == '__main__':
    unittest.main()
