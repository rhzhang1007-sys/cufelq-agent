"""新闻模块的截止、防误读、反馈和风险边界；全部使用虚构材料，无网络。"""

from copy import deepcopy
from datetime import date
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'submission'))
from news import (NewsParameters, baseline_event, candidate_additions, extract_events,
                  aggregate_events, importance, news_data_status, score_event, validate_events, visible_articles)


COMPANY = {'symbol': '600001', 'name': '示例股份'}
CALENDAR = ['2026-11-10', '2026-11-11', '2026-11-12', '2026-11-13', '2026-11-16']


def article(title='示例股份签订1000万元合同，占上年营收10%', identifier='a', published='2026-11-10', content=None):
    return {'document_id': identifier, 'published_date': published, 'title': title,
            'url': 'https://example.invalid/' + identifier, 'content': content}


def event_for(source):
    event = baseline_event(source, COMPANY)
    valid, _ = validate_events({'events': [event], 'reviewed_document_ids': [source['document_id']]},
                               [source], [COMPANY], '2026-11-17')
    return valid[0]


def mark_new_fact(event, sudden=True, materiality='medium'):
    event.update(information_change='first_seen', novelty_basis='fresh_disclosure',
                 incremental_fact=event['evidence_quote'], opportunity_evidence_quote=event['evidence_quote'],
                 materiality_basis_quote=event['evidence_quote'], materiality=materiality,
                 impact_path='operations', opportunity_type='sudden_positive' if sudden else 'ordinary_positive')
    return event


def bars(stock=0.02, market=0.0):
    return ({('600001', '2026-11-11'): {'close': 100 * (1 + stock), 'pre_close': 100}},
            {'2026-11-11': {'close': 100 * (1 + market), 'pre_close': 100}})


class NewsTest(unittest.TestCase):
    def test_aggregate_rejects_percent_scale_input(self):
        with self.assertRaisesRegex(ValueError,'EXPECT_MINUS1_TO_PLUS1'):
            aggregate_events([{'symbol':'600001','news_score':33.33}])

    def test_all_news_scores_use_signed_unit_interval(self):
        for direction in [-1,0,1]:
            source=event_for(article())
            source['direction']=direction
            p,b=bars(stock=.05*direction)
            for cutoff in ['2026-11-11','2026-11-12']:
                result=score_event(source,CALENDAR,p,b,cutoff)
                self.assertGreaterEqual(result['base_score'],-1)
                self.assertLessEqual(result['base_score'],1)
                self.assertGreaterEqual(result['news_score'],-1)
                self.assertLessEqual(result['news_score'],1)
                self.assertEqual(result['score_scale'],'signed_unit_interval')

    def test_date_only_news_cannot_enter_same_day(self):
        self.assertEqual(visible_articles([article()], '2026-11-10'), [])
        with self.assertRaises(ValueError):
            score_event(event_for(article()), CALENDAR, {}, {}, '2026-11-10')

    def test_no_reaction_until_first_following_session_has_closed(self):
        p, b = bars()
        event = event_for(article())
        first = score_event(event, CALENDAR, p, b, '2026-11-11')
        second = score_event(event, CALENDAR, p, b, '2026-11-12')
        self.assertEqual(first['market_feedback']['status'], 'NOT_READY')
        self.assertEqual(second['market_feedback']['status'], 'SUPPORTED')

    def test_market_up_more_can_contradict_a_positive_event(self):
        p, b = bars(stock=0.01, market=0.04)
        result = score_event(event_for(article()), CALENDAR, p, b, '2026-11-12')
        self.assertEqual(result['market_feedback']['status'], 'CONTRADICTED')
        self.assertGreater(result['news_score'], 0)  # 降权，不把原意改成利空。
        self.assertEqual(result['direction'], 1)

    def test_future_price_never_changes_past_score(self):
        p, b = bars()
        source = event_for(article())
        before = score_event(source, CALENDAR, p, b, '2026-11-12')
        p[('600001', '2026-11-12')] = {'close': 1, 'pre_close': 100}
        b['2026-11-12'] = {'close': 100, 'pre_close': 1}
        after = score_event(source, CALENDAR, p, b, '2026-11-12')
        self.assertEqual(before, after)

    def test_reaction_is_updated_with_new_completed_sessions(self):
        p, b = bars(stock=0.03)
        p[('600001', '2026-11-12')] = {'close': 90, 'pre_close': 100}
        b['2026-11-12'] = {'close': 100, 'pre_close': 100}
        source = event_for(article())
        self.assertEqual(score_event(source, CALENDAR, p, b, '2026-11-12')['market_feedback']['status'], 'SUPPORTED')
        self.assertEqual(score_event(source, CALENDAR, p, b, '2026-11-13')['market_feedback']['status'], 'CONTRADICTED')

    def test_missing_benchmark_is_not_treated_as_flat_market(self):
        p, _ = bars()
        result = score_event(event_for(article()), CALENDAR, p, {}, '2026-11-12')
        self.assertEqual(result['market_feedback']['status'], 'MISSING_PRICE')
        self.assertEqual(result['market_feedback']['multiplier'], 1)

    def test_non_reduction_is_not_misread_as_selling(self):
        for title in ['示例股份承诺未来6个月不减持', '示例股份股东终止减持计划']:
            event = event_for(article(title))
            self.assertEqual(event['direction'], 1)
            self.assertLessEqual(importance(event), 1)

    def test_meeting_is_not_earnings_growth(self):
        event = event_for(article('示例股份关于召开2026年业绩说明会的公告'))
        self.assertEqual(importance(event), 0)

    def test_h_share_buyback_is_not_a_share_buyback(self):
        event = event_for(article('示例股份(01234.HK)已回购1000万港元'))
        self.assertEqual(event['asset_scope'], 'H')
        self.assertEqual(importance(event), 1)

    def test_small_disclosed_buyback_scale_limits_grade(self):
        source = article('示例股份首次回购10000股', content='示例股份回购占公司总股本的0.07%。')
        self.assertEqual(importance(event_for(source)), 1)

    def test_negative_or_missing_news_does_not_create_guilt(self):
        event = event_for(article('示例股份被立案调查'))
        self.assertTrue(event['risk_hint'])
        self.assertFalse(event['block_new'])
        self.assertEqual(event['risk_action'], 'ALERT_ONLY')
        empty = extract_events([article('其他公司普通消息')], [COMPANY], '2026-11-12')
        self.assertEqual(empty['events'], [])

    def test_invented_evidence_is_rejected(self):
        source = article()
        fake = baseline_event(source, COMPANY)
        fake['evidence_quote'] = '不存在于材料的收入增长999%'
        valid, issues = validate_events({'events': [fake]}, [source], [COMPANY], '2026-11-12')
        self.assertEqual(valid, [])
        self.assertIn('INVALID_EVIDENCE_OR_FIELDS', issues)

    def test_same_source_republished_does_not_reset_availability(self):
        first = article()
        second = {**first, 'published_date': '2026-11-11', 'document_id': 'b'}
        self.assertEqual(len(visible_articles([first, second], '2026-11-12')), 1)
        self.assertEqual(visible_articles([first, second], '2026-11-12')[0]['published_date'], '2026-11-10')

    def test_future_cancellation_cannot_erase_past_signal(self):
        first = article()
        later = article('示例股份取消该合同', 'b', '2026-11-12')
        initial, cancellation = baseline_event(first, COMPANY), baseline_event(later, COMPANY)
        cancellation.update(event_type='order', stage='cancelled', direction=-1,
                            related_document_ids=['a'], information_change='update')
        valid, _ = validate_events({'events': [initial, cancellation], 'reviewed_document_ids': ['a','b']},
                                   [first, later], [COMPANY], '2026-11-13')
        old = valid[0]
        self.assertGreater(score_event(old, CALENDAR, {}, {}, '2026-11-11')['news_score'], 0)
        self.assertEqual(score_event(old, CALENDAR, {}, {}, '2026-11-13')['news_score'], 0)

    def test_unknown_universe_never_creates_approved_candidates(self):
        event = event_for(article())
        mark_new_fact(event)
        scored = score_event(event, CALENDAR, {}, {}, '2026-11-11')
        self.assertEqual(candidate_additions([scored], None, []), [])
        self.assertEqual(candidate_additions([scored], {'600001'}, [], {'600001'}), [])
        self.assertEqual(candidate_additions([scored], {'600001'}, []), ['600001'])

    def test_model_error_uses_explicit_rule_fallback(self):
        class BrokenModel:
            def generate_json(self, *args, **kwargs):
                raise RuntimeError('private provider diagnostics must not be copied')
        result = extract_events([article()], [COMPANY], '2026-11-12', BrokenModel(), available_seconds=700)
        self.assertEqual(result['method'], 'rule_title_baseline')
        self.assertIn('LLM_UNAVAILABLE_RULE_FALLBACK', result['issues'])
        self.assertNotIn('private', repr(result))

    def test_json_adapter_accepts_valid_structured_event(self):
        source = article()
        raw = baseline_event(source, COMPANY)
        payload = {key: value for key, value in raw.items()
                   if key not in {'analysis_method', 'interpretation_status'}}
        class OfflineModel:
            def generate_json(self, *args, **kwargs):
                return SimpleNamespace(content={'events': [payload], 'reviewed_document_ids': ['a']})
        result = extract_events([source], [COMPANY], '2026-11-12', OfflineModel(), available_seconds=700)
        self.assertEqual(result['method'], 'llm_json')
        self.assertEqual(len(result['events']), 1)

    def test_unconfirmed_budget_does_not_call_model(self):
        class ForbiddenModel:
            def generate_json(self, *args, **kwargs):
                raise AssertionError('不应启动模型')
        result = extract_events([article()], [COMPANY], '2026-11-12', ForbiddenModel())
        self.assertIn('LLM_BUDGET_NOT_CONFIRMED_RULE_FALLBACK', result['issues'])

    def test_other_company_evidence_cannot_be_assigned_to_target(self):
        other = {'symbol': '600002', 'name': '另一公司'}
        source = article('示例股份利润增长20%；另一公司利润下降30%')
        fake = baseline_event(source, COMPANY)
        fake['evidence_quote'] = '另一公司利润下降30%'
        valid, issues = validate_events({'events': [fake], 'reviewed_document_ids': ['a']},
                                       [source], [COMPANY, other], '2026-11-12')
        self.assertEqual(valid, [])
        self.assertIn('AMBIGUOUS_COMPANY_EVIDENCE', issues)

    def test_supported_event_can_enter_after_a_day_of_observation(self):
        event = event_for(article())
        mark_new_fact(event)
        p, b = bars(stock=0.03)
        scored = score_event(event, CALENDAR, p, b, '2026-11-12')
        self.assertEqual(scored['age'], 1)
        self.assertEqual(candidate_additions([scored], {'600001'}, []), ['600001'])
        self.assertEqual(candidate_additions([scored], {'600001'}, [], {'600001'}), [])

    def test_confirmation_window_does_not_turn_old_events_into_new_entries(self):
        event = event_for(article())
        mark_new_fact(event)
        p, b = bars(stock=0.03)
        for d in ['2026-11-12', '2026-11-13']:
            p[('600001', d)] = {'close': 100, 'pre_close': 100}
            b[d] = {'close': 100, 'pre_close': 100}
        scored = score_event(event, CALENDAR, p, b, '2026-11-16')
        self.assertEqual(scored['market_feedback']['status'], 'SUPPORTED')
        self.assertEqual(candidate_additions([scored], {'600001'}, []), [])

    def test_unconfirmed_alert_does_not_act_as_hard_exclusion(self):
        event = event_for(article())
        mark_new_fact(event)
        event['risk_hint'] = True
        scored = score_event(event, CALENDAR, {}, {}, '2026-11-11')
        self.assertEqual(candidate_additions([scored], {'600001'}, []), ['600001'])

    def test_recent_other_company_not_crowded_out_by_many_old_articles(self):
        other = {'symbol': '600002', 'name': '另一公司'}
        sources = [article(identifier=f'old{i}') for i in range(30)]
        sources.append(article('另一公司签订2000万元合同', 'new', '2026-11-11'))
        result = extract_events(sources, [COMPANY, other], '2026-11-12')
        self.assertIn('600002', {e['symbol'] for e in result['events']})
        self.assertTrue(result['truncated'])
        self.assertEqual(result['coverage']['omitted_documents'], 25)

    def test_focus_selection_reserves_capacity_for_outside_events(self):
        companies = [{'symbol': str(600100+i), 'name': f'焦点公司{i:02d}'} for i in range(30)]
        sources = [article(c['name']+'签订2000万元合同', 'd'+c['symbol']) for c in companies]
        focus = {c['symbol'] for c in companies[:25]}
        result = extract_events(sources, companies, '2026-11-12', focus_symbols=focus)
        selected = {e['symbol'] for e in result['events']}
        self.assertEqual(len(selected & focus), 4)
        self.assertEqual(len(selected - focus), 2)

    def test_public_research_body_is_not_silently_used_by_agent(self):
        source = article(content='补读正文包含另一公司与后来发生的事。')
        source['content_source'] = 'public_research_enrichment'
        result = extract_events([source], [COMPANY], '2026-11-12')
        self.assertIn('RESEARCH_BODY_EXCLUDED_FROM_AGENT', result['issues'])
        self.assertFalse(result['events'][0]['body_available'])

    def test_cancelled_or_unimplemented_buyback_is_not_positive_execution(self):
        for title in ['示例股份终止回购计划', '示例股份尚未实施回购', '示例股份回购注销限制性股票']:
            event = event_for(article(title))
            self.assertEqual(event['direction'], 0)
            self.assertNotEqual(event['stage'], 'implemented')

    def test_analyst_rating_is_not_share_purchase(self):
        event = event_for(article('券商维持示例股份增持评级'))
        self.assertEqual(importance(event), 0)

    def test_narrower_loss_and_mixed_financial_changes_are_distinguished(self):
        self.assertEqual(event_for(article('示例股份预计亏损收窄50%'))['direction'], 1)
        self.assertEqual(event_for(article('示例股份营收增长20%但净利润下降10%'))['direction'], 0)

    def test_news_freshness_does_not_treat_old_sample_as_current_coverage(self):
        status = news_data_status([article()], '2026-11-13', CALENDAR, source_complete=False)
        self.assertEqual(status['latest_observed_date'], '2026-11-10')
        self.assertEqual(status['closed_sessions_after_latest'], 2)
        self.assertFalse(status['source_query_complete'])
        self.assertEqual(status['content_mode'], 'HEADLINES_ONLY')

    def test_no_news_is_not_a_risk_verdict(self):
        status = news_data_status([], '2026-11-12', CALENDAR)
        self.assertIsNone(status['latest_observed_date'])
        self.assertIsNone(status['source_query_complete'])
        self.assertNotIn('block_new', status)

    def test_small_but_specific_event_can_gain_candidate_attention_after_response(self):
        event = event_for(article('示例股份拟回购1000万元股份'))
        mark_new_fact(event, sudden=False, materiality='low')
        first = score_event(event, CALENDAR, {}, {}, '2026-11-11')
        self.assertEqual(first['importance'], 1)
        self.assertEqual(candidate_additions([first], {'600001'}, []), [])
        p, b = bars(stock=0.03)
        later = score_event(event, CALENDAR, p, b, '2026-11-12')
        self.assertEqual(candidate_additions([later], {'600001'}, []), ['600001'])
        self.assertEqual(later['importance'], 1)  # 提高关注资格，不改写为重大事实。

    def test_unknown_event_stage_does_not_become_an_event_candidate_from_price_alone(self):
        event = event_for(article())
        event.update(stage='unknown', information_change='first_seen')
        p, b = bars(stock=0.03)
        later = score_event(event, CALENDAR, p, b, '2026-11-12')
        self.assertEqual(candidate_additions([later], {'600001'}, []), [])

    def test_absolute_order_or_buyback_number_alone_does_not_upgrade_scale(self):
        for title in ['示例股份签订1000万元合同', '示例股份首次回购10000股']:
            self.assertEqual(importance(event_for(article(title))), 1)
        comparable = event_for(article('示例股份签订1000万元合同，占上年营收10%'))
        self.assertEqual(importance(comparable), 2)

    def test_weekend_news_can_be_used_on_monday_without_monday_closing_price(self):
        source = article(published='2026-11-14')
        self.assertEqual(len(visible_articles([source], '2026-11-16')), 1)
        monday = score_event(event_for(source), CALENDAR, {}, {}, '2026-11-16')
        self.assertEqual(monday['first_usable_session'], '2026-11-16')
        self.assertEqual(monday['market_feedback']['status'], 'NOT_READY')


if __name__ == '__main__':
    unittest.main()
