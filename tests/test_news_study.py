"""固定事件的分数实验不得重做提取、混用截止或修改原始模型记录。无网络。"""

from contextlib import redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'submission')]
import run_news_study
from news import baseline_event


class SavedStudyTest(unittest.TestCase):
    def fixture(self,folder):
        article={'document_id':'a','published_date':'2026-11-10','title':'示例股份签订合同，占上年营收20%'}
        companies=[{'symbol':'600001','name':'示例股份'}]
        raw=baseline_event(article,companies[0])
        payload={'events':[raw],'reviewed_document_ids':['a'],'deferred_document_ids':[]}
        model={'real_model_response_received':True,'raw_model_content':payload}
        path=folder/'news-result.json';path.write_text(json.dumps(model,ensure_ascii=False))
        (folder/'selected-news.json').write_text(json.dumps({'as_of':'2026-11-12','records':[article]},ensure_ascii=False))
        return path,companies

    def test_saved_event_mode_reuses_records_and_keeps_unit_scale(self):
        with TemporaryDirectory() as name:
            folder=Path(name).resolve();path,companies=self.fixture(folder)
            before=path.read_bytes()
            with patch.object(run_news_study,'ROOT',folder), \
                 patch.object(run_news_study,'baseline_event',side_effect=AssertionError('不重新提取事件')), \
                 redirect_stdout(StringIO()):
                status=run_news_study.study_saved_events(path,date(2026,11,12),companies,
                    ['2026-11-10','2026-11-11','2026-11-12'],
                    {('600001','2026-11-11'):{'close':103,'pre_close':100}},
                    {'2026-11-11':{'close':100,'pre_close':100}},'fictional reference')
            result=json.loads((folder/'output/news/parameter-trials.json').read_text())
            self.assertEqual(status,0)
            self.assertEqual(len(result['trials']),7)
            self.assertFalse(result['model_called_this_run'])
            self.assertFalse(result['strategy_returns_computed'])
            self.assertEqual(path.read_bytes(),before)
            for trial in result['trials']:
                self.assertTrue(-1<=trial['scores'][0]['news_score']<=1)

    def test_different_cutoff_is_not_silently_reused(self):
        with TemporaryDirectory() as name:
            folder=Path(name).resolve();path,companies=self.fixture(folder)
            with patch.object(run_news_study,'ROOT',folder),self.assertRaisesRegex(ValueError,'截止日'):
                run_news_study.study_saved_events(path,date(2026,11,13),companies,[],{}, {},'fictional')


if __name__=='__main__':
    unittest.main()
