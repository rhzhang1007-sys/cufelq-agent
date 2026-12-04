"""全量输入、逐批评审和预算耗尽边界；不调用网络模型。"""

from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'submission'))
from news import extract_events_batched

COMPANIES = [{'symbol':'600001','name':'示例股份'}]


def source(count=50):
    return [{'document_id':str(i),'title':f'示例股份签订合同{i}',
             'published_date':'2026-11-10'} for i in range(count)]


class ReviewingClient:
    def __init__(self,elapsed=None,defer=False,fail=False):
        self.calls,self.elapsed,self.defer,self.fail = 0,elapsed,defer,fail

    def generate_json(self,prompt,**kwargs):
        self.calls += 1
        if self.elapsed is not None:
            self.elapsed[0] += 300
        if self.fail:
            raise RuntimeError('fictional failure')
        articles = json.loads(prompt.split('\n材料：',1)[1])
        identifiers = [a['document_id'] for a in articles]
        payload = {'events':[], 'reviewed_document_ids':[] if self.defer else identifiers,
                   'deferred_document_ids':identifiers if self.defer else []}
        return type('Response',(),{'content':payload})()


class NewsBatchTest(unittest.TestCase):
    def test_50_news_are_not_truncated_to_single_batch(self):
        model = ReviewingClient()
        result = extract_events_batched(source(),COMPANIES,'2026-11-11',model,900)
        self.assertEqual(model.calls,9)
        self.assertEqual(result['coverage']['llm_acknowledged_documents'],50)
        self.assertEqual(result['coverage']['omitted_documents'],0)
        self.assertFalse(result['truncated'])

    def test_rule_scan_covers_all_matching_input_without_llm(self):
        result = extract_events_batched(source(),COMPANIES,'2026-11-11')
        self.assertEqual(len(result['events']),50)
        self.assertEqual(result['model_calls'],0)
        self.assertFalse(result['coverage']['all_matched_input_acknowledged_by_llm'])

    def test_budget_exhaustion_keeps_unreviewed_explicit(self):
        elapsed = [0]
        model = ReviewingClient(elapsed)
        result = extract_events_batched(source(),COMPANIES,'2026-11-11',model,900,clock=lambda:elapsed[0])
        self.assertEqual(model.calls,1)
        self.assertEqual(result['coverage']['llm_acknowledged_documents'],6)
        self.assertEqual(len(result['coverage']['unreviewed_document_ids']),44)
        self.assertIn('PLANNING_TIME_BUDGET_NO_MORE_MODEL_CALLS',result['issues'])

    def test_model_failure_is_not_automatically_retried_for_all_batches(self):
        model = ReviewingClient(fail=True)
        result = extract_events_batched(source(),COMPANIES,'2026-11-11',model,900)
        self.assertEqual(model.calls,1)
        self.assertEqual(len(result['coverage']['unreviewed_document_ids']),50)
        self.assertIn('MODEL_FAILED_NO_AUTOMATIC_RETRY',result['issues'])

    def test_continuous_deferred_receipt_cannot_loop_forever(self):
        model = ReviewingClient(defer=True)
        result = extract_events_batched(source(2),COMPANIES,'2026-11-11',model,900)
        self.assertEqual(model.calls,2)
        self.assertEqual(len(result['coverage']['unreviewed_document_ids']),2)

    def test_unmatched_macro_news_are_tracked_not_claimed_as_company_reviewed(self):
        articles = source(1)+[{'document_id':'macro','title':'央行发布政策消息','published_date':'2026-11-10'}]
        result = extract_events_batched(articles,COMPANIES,'2026-11-11')
        self.assertEqual(result['coverage']['visible_documents'],2)
        self.assertEqual(result['coverage']['unmatched_document_ids'],['macro'])


if __name__ == '__main__':
    unittest.main()
