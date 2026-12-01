"""本地手动验证入口的关键边界；不连接网络，不读取真实模型密钥。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'submission'))
from arena_sdk.errors import LLMClientError
from arena_sdk.llm.openai_client import OpenAICompatibleLLMClient
from news import EVENT_SCHEMA, baseline_event, extract_events
from verify_news_llm import RecordedClient, safe_error
import verify_news_llm
import certifi


class ManualLLMTest(unittest.TestCase):
    def test_manual_fulltext_sample_prefers_direct_subject_and_does_not_use_public_enrichment(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            p=Path(folder);(p/'headers').mkdir();(p/'bodies').mkdir()
            (p/'securities.json').write_text(json.dumps({'records':[{'symbol':'600001','name':'示例股份'}]}))
            rows=[{'document_id':'a','published_date':'2026-11-10','title':'行业回顾','content':'示例股份只被顺带提到'},
                  {'document_id':'z','published_date':'2026-11-10','title':'示例股份签订合同','content':'示例股份披露合同正文'},
                  {'document_id':'b','published_date':'2026-11-10','title':'示例股份回购','content':'公开补读',
                   'content_source':'public_research_enrichment'}]
            (p/'bodies/2026-11-10.json').write_text(json.dumps({'records':rows}))
            from datetime import date
            selected,_=verify_news_llm.load_sample(p,date(2026,11,18),['示例股份'],1,require_bodies=True)
            self.assertEqual(selected[0]['document_id'],'z')

    def test_default_local_client_uses_a_trusted_certificate_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'.env'
            path.write_text('ARENA_LLM_BASE_URL=https://example.invalid/v1\n'
                            'ARENA_LLM_API_KEY=fictional-key\nARENA_LLM_MODEL=fictional-model\n')
            path.chmod(0o600)
            with patch.object(verify_news_llm,'ROOT',Path(folder)):
                client = verify_news_llm.make_client()
        self.assertEqual(client.ca_file,certifi.where())

    def test_json_object_client_gets_full_schema_in_actual_prompt(self):
        article = {'document_id':'example','title':'示例股份签订合同，占上年营收20%',
                   'published_date':'2026-11-10'}
        company = {'symbol':'600001','name':'示例股份'}
        raw = baseline_event(article, company)
        allowed = EVENT_SCHEMA['properties']['events']['items']['properties']
        event = {key:value for key,value in raw.items() if key in allowed}
        payload = {'events':[event],'reviewed_document_ids':['example'],'deferred_document_ids':[]}
        response = {'choices':[{'message':{'content':json.dumps(payload,ensure_ascii=False)}}]}
        client = OpenAICompatibleLLMClient('https://example.invalid/v1','fictional-key','fictional-model')
        with patch.object(OpenAICompatibleLLMClient, '_request', return_value=response) as wire:
            result = extract_events([article],[company],'2026-11-11', client, available_seconds=700)
        self.assertEqual(result['method'], 'llm_json')
        self.assertEqual(len(result['events']), 1)
        body = wire.call_args.args[0]
        self.assertEqual(body['response_format']['type'], 'json_object')
        self.assertIn('"risk_claim_status"',body['messages'][0]['content'])
        self.assertIn('"required"',body['messages'][0]['content'])

    def test_recorded_failure_is_not_replaced_by_success_on_rule_fallback(self):
        class FailedClient:
            def generate_json(self, *args, **kwargs):
                raise LLMClientError(code='LLM_SERVICE_UNAVAILABLE',message='HTTP 401 private-provider-text')
        recorded = RecordedClient(FailedClient())
        article = {'document_id':'a','title':'示例股份签订合同','published_date':'2026-11-10'}
        result = extract_events([article],[{'symbol':'600001','name':'示例股份'}],
                                '2026-11-11', recorded, available_seconds=700)
        self.assertEqual(result['method'],'rule_title_baseline')
        self.assertEqual(recorded.calls,1)
        self.assertIsNone(recorded.raw)
        self.assertEqual(recorded.failure['http_status'],401)
        self.assertNotIn('private-provider-text',str(recorded.failure))

    def test_error_report_does_not_copy_provider_message_or_credential(self):
        secret = 'DO_NOT_LOG_THIS_SECRET'
        result = safe_error(RuntimeError(secret))
        self.assertNotIn(secret,str(result))
        self.assertEqual(result['code'],'RuntimeError')


if __name__ == '__main__':
    unittest.main()
