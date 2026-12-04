"""突发事件、风险动作、因子尺度和跨日解释的独立边界测试。材料全部虚构。"""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'submission'))
from news import baseline_event, extract_events, importance, score_event, validate_events
from news import CandidatePolicy, FACTOR_WEIGHTS, IntegrationPolicy, parameter_manifest
from news import evaluate_news_events
from news import (apply_news_risk_caps, build_news_risk_decisions, rank_with_news,
                         select_event_candidates, weighted_factor_score)
from news import build_news_prompt

COMPANY = {'symbol': '600001', 'name': '示例股份'}
CALENDAR = ['2026-11-10', '2026-11-11', '2026-11-12', '2026-11-13']


def checked_event(title='示例股份新签合同，占上年营收20%', content=None, identifier='a', published='2026-11-10', **updates):
    article = {'document_id': identifier, 'published_date': published, 'title': title,
               'content': content, 'url': 'https://example.invalid/' + identifier}
    raw = baseline_event(article, COMPANY)
    raw.update(updates)
    valid, issues = validate_events({'events': [raw], 'reviewed_document_ids': [identifier]},
                                    [article], [COMPANY], '2026-11-14')
    if not valid:
        raise AssertionError(issues)
    return valid[0]


def sudden_event(**updates):
    title = '示例股份新签合同，占上年营收20%'
    fields = dict(information_change='first_seen', novelty_basis='fresh_disclosure',
                  opportunity_type='sudden_positive', incremental_fact='新增具有约束力的合同',
                  opportunity_evidence_quote=title, materiality='medium', materiality_basis_quote=title,
                  impact_path='earnings', reason='新增业务可能增加收入，履约仍有条件')
    fields.update(updates)
    return checked_event(title, **fields)


def fresh_score(event):
    return score_event(event, CALENDAR, {}, {}, '2026-11-11')


class CandidateBoundaryTest(unittest.TestCase):
    def test_unknown_materiality_plan_still_has_a_numeric_weak_signal(self):
        text='示例股份拟回购3亿元，预计约占公司目前总股本的0.97%'
        event=checked_event(text,text,event_type='buyback',stage='planned',direction=1,
                            materiality='unknown',materiality_basis_quote=text)
        self.assertAlmostEqual(event['buyback_share_fraction'],.0097)
        scored=fresh_score(event)
        self.assertEqual(scored['importance'],1)
        self.assertAlmostEqual(scored['news_score'],1/3)

    def test_current_event_quote_precedes_historical_buyback_ratio(self):
        title='示例股份首次回购10000股'
        current='本次回购约占公司目前总股本的0.07%'
        text='2024年回购占公司总股本的2%。'+current
        event=checked_event(title,text,materiality='high',materiality_basis_quote=current,
                            impact_path='demand_supply')
        self.assertAlmostEqual(event['buyback_share_fraction'],.0007)
        self.assertEqual(importance(event),1)

    def test_qualitative_operating_catalyst_can_enter_without_inventing_numbers(self):
        text = '示例股份核心产品获得正式销售许可，可进入此前无法进入的市场'
        event = checked_event(text, text, event_type='product', stage='disclosed', direction=1,
                              claim_status='reported_fact', opportunity_type='sudden_positive',
                              information_change='first_seen', novelty_basis='fresh_disclosure',
                              incremental_fact='核心产品获得正式许可', opportunity_evidence_quote=text,
                              materiality='medium', materiality_basis_quote=text, impact_path='operations')
        self.assertEqual(importance(event), 2)
        self.assertTrue(select_event_candidates([fresh_score(event)], {'600001'}, [])['selected'])

    def test_quoted_analyst_is_not_a_company_operating_catalyst(self):
        event = sudden_event(company_role='quoted_analyst')
        self.assertEqual(importance(event), 0)
        self.assertFalse(select_event_candidates([fresh_score(event)], {'600001'}, [])['selected'])

    def test_no_qualified_news_returns_empty_without_filling_quota(self):
        ordinary = fresh_score(checked_event())
        result = select_event_candidates([ordinary], {'600001'}, [])
        self.assertEqual(result['selected'], [])
        self.assertTrue(result['audit'][0]['reasons'])
        self.assertEqual(select_event_candidates([], {'600001'}, [])['selected'], [])

    def test_material_new_event_has_independent_initial_entry(self):
        result = select_event_candidates([fresh_score(sudden_event())], {'600001'}, [])
        self.assertEqual(result['selected'][0]['route'], 'sudden_positive')

    def test_ordinary_positive_is_not_relabeled_as_sudden(self):
        event = sudden_event(opportunity_type='ordinary_positive')
        result = select_event_candidates([fresh_score(event)], {'600001'}, [])
        self.assertFalse(result['selected'])
        self.assertIn('ORDINARY_POSITIVE_IS_NOT_SUDDEN_OPPORTUNITY', result['audit'][0]['reasons'])

    def test_first_seen_in_sample_is_insufficient(self):
        result = select_event_candidates([fresh_score(sudden_event(novelty_basis='sample_first_seen_only'))], {'600001'}, [])
        self.assertFalse(result['selected'])

    def test_delayed_url_is_only_a_freshness_warning_not_backdated_availability(self):
        event = sudden_event()
        event['possible_republication'] = True
        result = select_event_candidates([fresh_score(event)], {'600001'}, [])
        self.assertFalse(result['selected'])
        self.assertEqual(fresh_score(event)['first_usable_session'], '2026-11-11')

    def test_rumor_or_history_never_forces_initial_sudden_entry(self):
        for status in ['rumor', 'historical', 'denial', 'unclear']:
            result = select_event_candidates([fresh_score(sudden_event(claim_status=status))], {'600001'}, [])
            self.assertFalse(result['selected'])

    def test_economic_inference_does_not_need_to_be_a_fabricated_quote(self):
        event = sudden_event(reason='合同可能提高未来收入，但实际利润还取决于成本')
        self.assertTrue(select_event_candidates([fresh_score(event)], {'600001'}, [])['selected'])

    def test_low_scale_buyback_cannot_become_major_from_model_label(self):
        title = '示例股份首次回购10000股'
        content = '示例股份公告：回购股份占公司总股本的0.07%。'
        event = checked_event(title, content, opportunity_type='sudden_positive', information_change='first_seen',
                              novelty_basis='fresh_disclosure', incremental_fact='首次执行回购',
                              opportunity_evidence_quote=title, materiality='high',
                              materiality_basis_quote=content, impact_path='demand_supply')
        scored = fresh_score(event)
        self.assertEqual(scored['importance'], 1)
        self.assertFalse(select_event_candidates([scored], {'600001'}, [])['selected'])

    def test_declared_capacity_is_maximum_not_daily_count(self):
        result = select_event_candidates([fresh_score(sudden_event())], {'600001'}, [],
                                         policy=CandidatePolicy(max_additions=5))
        self.assertEqual(len(result['selected']), 1)
        disabled = select_event_candidates([fresh_score(sudden_event())], {'600001'}, [],
                                            policy=CandidatePolicy(max_additions=0))
        self.assertEqual(disabled['selected'], [])


class RiskPolicyTest(unittest.TestCase):
    def credit(self, **changes):
        text = '示例股份已发生主要债务违约，未能按期偿付。'
        values = dict(event_type='regulatory', direction=-1, risk_hint=True, risk_category='credit',
                      risk_claim_status='confirmed', risk_severity='high', risk_resolution='active',
                      risk_evidence_quote=text)
        values.update(changes)
        return checked_event(text, text, **values)

    def test_unconfirmed_risk_is_watch_not_ban(self):
        decision = build_news_risk_decisions([self.credit(risk_claim_status='alleged')], '2026-11-11')['600001']
        self.assertEqual(decision['action'], 'WATCH')
        self.assertFalse(decision['block_new'])

    def test_historical_or_unclear_active_status_cannot_trigger_a_hard_action(self):
        for changes in [{'claim_status':'historical'}, {'risk_resolution':'unknown'}]:
            self.assertEqual(build_news_risk_decisions([self.credit(**changes)], '2026-11-11')['600001']['action'], 'WATCH')

    def test_headline_only_is_not_conclusive_risk_evidence(self):
        event = self.credit(); event['body_available'] = False
        self.assertEqual(build_news_risk_decisions([event], '2026-11-11')['600001']['action'], 'WATCH')

    def test_investigation_does_not_equal_confirmed_accounting_fraud(self):
        quote = '示例股份收到立案告知书，涉嫌信息披露违法。'
        event = checked_event(quote, quote, event_type='regulatory', direction=-1, risk_hint=True,
                              risk_category='regulatory', risk_claim_status='confirmed',
                              risk_severity='critical', risk_evidence_quote=quote)
        self.assertEqual(build_news_risk_decisions([event], '2026-11-11')['600001']['action'], 'WATCH')

    def test_confirmed_credit_rule_blocks_increase_and_caps_weight(self):
        decisions = build_news_risk_decisions([self.credit()], '2026-11-11')
        self.assertEqual(decisions['600001']['action'], 'NO_INCREASE')
        target = apply_news_risk_caps({'600001': .10}, {'600001': .08}, decisions)
        self.assertEqual(target['600001'], .05)
        self.assertEqual(apply_news_risk_caps({'600001': .10}, {}, decisions)['600001'], 0)

    def test_positive_price_or_positive_news_does_not_remove_risk_rule(self):
        positive = fresh_score(sudden_event())
        decisions = build_news_risk_decisions([self.credit()], '2026-11-11')
        self.assertFalse(select_event_candidates([positive], {'600001'}, [], risk_decisions=decisions)['selected'])

    def test_listing_exit_is_target_intent_not_claimed_execution(self):
        quote = '示例股份收到终止上市决定。'
        event = checked_event(quote, quote, event_type='regulatory', direction=-1, risk_hint=True,
                              risk_category='listing', risk_claim_status='confirmed', risk_severity='high',
                              risk_evidence_quote=quote, claim_status='reported_fact', risk_resolution='active')
        decisions = build_news_risk_decisions([event], '2026-11-11')
        self.assertEqual(decisions['600001']['action'], 'EXIT_WHEN_SELLABLE')
        self.assertEqual(apply_news_risk_caps({}, {'600001': .08}, decisions)['600001'], 0)

    def test_missing_existing_holding_is_not_an_implicit_sell(self):
        target = apply_news_risk_caps({'600001': .05}, {'600002': .04}, {})
        self.assertEqual(target['600002'], .04)

    def test_repeated_cap_does_not_halve_every_five_minutes(self):
        decisions = build_news_risk_decisions([self.credit()], '2026-11-11')
        first = apply_news_risk_caps({'600001': .10}, {'600001': .08}, decisions)
        second = apply_news_risk_caps({'600001': .10}, first, decisions)
        self.assertEqual(first, second)

    def test_resolution_requires_new_explicit_source_and_does_not_clear_external_restriction(self):
        original = self.credit()
        quote = '示例股份相关债务已全额偿付，违约事项已解除。'
        update = checked_event(quote, quote, identifier='b', published='2026-11-12',
                                event_type='regulatory', risk_hint=True, risk_category='credit',
                                risk_claim_status='confirmed', risk_severity='high', risk_resolution='resolved',
                                risk_evidence_quote=quote)
        update['related_document_ids'] = ['a']
        self.assertTrue(build_news_risk_decisions([original, update], '2026-11-11')['600001']['block_new'])
        self.assertNotIn('600001', build_news_risk_decisions([original, update], '2026-11-13'))
        self.assertTrue(build_news_risk_decisions([original, update], '2026-11-13', {'600001'})['600001']['block_new'])


class IntegrationAndFeedbackTest(unittest.TestCase):
    def test_runtime_uses_new_prompt_and_tracks_deferred_documents(self):
        class FakeLLM:
            def generate_json(self, prompt, **kwargs):
                self.prompt, self.kwargs = prompt, kwargs
                return type('Result', (), {'content': {'events': [], 'reviewed_document_ids': [],
                                                      'deferred_document_ids': ['a']}})()
        article = {'document_id':'a','published_date':'2026-11-10','title':'示例股份新签合同'}
        fake = FakeLLM()
        result = extract_events([article], [COMPANY], '2026-11-11', fake, available_seconds=700)
        self.assertIn('独立的突发利好评审', fake.prompt)
        self.assertIn('JSON Schema', fake.prompt)
        self.assertIn('"risk_claim_status"', fake.prompt)
        self.assertIn('"materiality_basis_quote"', fake.prompt)
        self.assertEqual(fake.kwargs['max_output_tokens'], 8192)
        self.assertIn('SOME_DOCUMENTS_NOT_REVIEWED', result['issues'])
        self.assertNotIn('DOCUMENT_REVIEW_RECEIPT_MISSING', result['issues'])

    def test_six_weights_match_image_and_missing_factor_is_not_zero_filled(self):
        self.assertAlmostEqual(sum(FACTOR_WEIGHTS.values()), 1)
        self.assertAlmostEqual(weighted_factor_score(dict.fromkeys(FACTOR_WEIGHTS, 1.0)), 1)
        with self.assertRaises(ValueError):
            weighted_factor_score({'IND_momentum': 1.0})

    def test_news_scale_is_bounded_in_factor_zscore_units(self):
        result = rank_with_news({'600001': .5, '600002': .55}, [{'symbol':'600001','news_score':1}],
                                ['600001','600002'], [])
        self.assertAlmostEqual(result['ranked_all'][0]['combined_score'], .60)
        self.assertAlmostEqual(result['ranked_all'][0]['news_adjustment_z'], .10)

    def test_legacy_percent_news_score_is_rejected_instead_of_silently_mixed(self):
        with self.assertRaisesRegex(ValueError,'EXPECT_MINUS1_TO_PLUS1'):
            rank_with_news({'600001':.5},[{'symbol':'600001','news_score':100}],['600001'],[])

    def test_normalization_preserves_the_previous_composite_contribution(self):
        for prior_score in [-100,-33.3333333333,0,4.1247895569,100]:
            normalized=prior_score/100
            result=rank_with_news({'600001':.5},[{'symbol':'600001','news_score':normalized}],['600001'],[])
            self.assertAlmostEqual(result['ranked_all'][0]['combined_score'],.5+.10*prior_score/100)

    def test_candidate_is_scored_before_final_top_k(self):
        extraction = {'events': [sudden_event()], 'method': 'fixture'}
        called = []
        def provider(symbols):
            called.extend(symbols)
            return {'600001': .5, '600002': .7}
        output = evaluate_news_events(extraction, '2026-11-11', CALENDAR, {}, {},
                                      {'600001','600002'}, ['600002'], provider)
        self.assertEqual(set(called), {'600001','600002'})
        self.assertIn('600001', output['daily_research_universe'])
        self.assertFalse(output['automatic_orders_sent'])

    def test_trade_attention_changes_without_rewriting_original_fact(self):
        event = sudden_event()
        prices = {('600001','2026-11-11'): {'pre_close':100,'close':103},
                  ('600001','2026-11-12'): {'pre_close':100,'close':90}}
        reference = {d:{'pre_close':100,'close':100} for d in ['2026-11-11','2026-11-12']}
        first = score_event(event, CALENDAR, prices, reference, '2026-11-12')
        later = score_event(event, CALENDAR, prices, reference, '2026-11-13')
        self.assertEqual((first['importance'], later['importance']), (2,2))
        self.assertEqual((first['trade_attention_level'], later['trade_attention_level']), (3,1))
        self.assertEqual(later['trade_label'], 'positive_faded_after_support')
        self.assertEqual(later['direction'], 1)

    def test_prompt_and_locked_manifest_make_empty_candidates_legitimate(self):
        prompt = build_news_prompt([], '2026-11-11')
        self.assertIn('没有合格事件可以输出空数组', prompt)
        self.assertIn('一般金融知识', prompt)
        self.assertIn('未来价格', prompt)
        manifest = parameter_manifest()
        self.assertEqual(manifest['integration']['news_adjustment_cap_z'], .10)
        self.assertEqual(manifest['integration']['positive_news_scale'], .20)
        self.assertEqual(manifest['candidates']['max_additions'], 5)

    def test_mild_earnings_not_overpenalized_and_llm_active_isolates_rule_noise(self):
        from submission.news import evaluate_news_events
        # 1) 个位数微降（<15%）在规则基线下归 0 级，LLM 下不升级为 2 级重罚；大幅下滑（36.96%）保留 2 级
        mild_rule = {
            'document_id': 'm1', 'symbol': '600398', 'event_type': 'earnings',
            'stage': 'disclosed', 'direction': -1, 'materiality': 'unknown',
            'asset_scope': 'company',
            'evidence_quote': '海澜之家：前三季度净利润同比下降7.24%',
            'analysis_method': 'rule_title_baseline', 'published_date': '2026-10-30',
        }
        mild_llm = dict(mild_rule, analysis_method='llm_json')
        severe_llm = dict(mild_llm, evidence_quote='白云机场：前三季度净利润同比减少36.96%')
        self.assertEqual(importance(mild_rule), 0)
        self.assertEqual(importance(mild_llm), 1)
        self.assertEqual(importance(severe_llm), 2)

        # 2) LLM 活跃时，未进 LLM 批次的非风控规则基线事件不得污染 stock_news
        extraction = {
            'model_calls': 1,
            'batches': [{'method': 'llm_json', 'documents': ['d_llm']}],
            'events': [
                {
                    'document_id': 'd_llm', 'symbol': '600001', 'event_type': 'earnings',
                    'stage': 'disclosed', 'direction': -1, 'materiality': 'medium',
                    'asset_scope': 'company',
                    'evidence_quote': '净利润同比下降35%', 'analysis_method': 'llm_json',
                    'published_date': '2026-11-10', 'risk_hint': False,
                },
                {
                    'document_id': 'd_rule', 'symbol': '600398', 'event_type': 'earnings',
                    'stage': 'disclosed', 'direction': -1, 'materiality': 'unknown',
                    'asset_scope': 'company',
                    'evidence_quote': '净利润同比下降20%', 'analysis_method': 'rule_title_baseline',
                    'published_date': '2026-11-10', 'risk_hint': False,
                },
            ],
        }
        res = evaluate_news_events(
            extraction, '2026-11-11', CALENDAR, {}, {}, ['600001', '600398'], ['600001', '600398'],
        )
        scored_syms = {r['symbol'] for r in res['stock_news']}
        self.assertIn('600001', scored_syms)
        self.assertNotIn('600398', scored_syms)


if __name__ == '__main__':
    unittest.main()
