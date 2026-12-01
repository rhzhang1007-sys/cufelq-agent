"""用已缓存课程样本检查新闻流程，不登录、不调用真实模型、不构造交易收益。"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'submission'))
from news import baseline_event, score_event, validate_events
from news import NEWS_SCORE_SCALE, parameter_manifest
from news import run_news_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--as-of', default='2026-11-18')
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.is_relative_to(ROOT):
        parser.error('缓存数据应在本项目内。')
    load = lambda name: json.loads((source / name).read_text())
    articles = [r for path in sorted((source / 'headers').glob('*.json'))
                for r in json.loads(path.read_text())['records']]
    securities = load('securities.json')['records']
    calendar = sorted({r['cal_date'] for r in load('calendar.json')['records']
                       if r['exchange'] == 'SSE' and str(r['is_open']) == '1'})
    prices = {(r['symbol'], r['trading_date']): r for r in load('stock_daily.json')['records']}
    reference = {r['trading_date']: r for r in load('market_reference.json')['records']}
    # 仅用历史参照名单测试传参，不能代替同学当前的合格池/基础池。
    eligible = set(load('reference_constituents.json')['members'])
    if eligible and not isinstance(next(iter(eligible)), str):
        raise ValueError('UNEXPECTED_REFERENCE_MEMBERS')
    base = load('price-manifest.json')['selected_symbols']
    result = run_news_pipeline(articles, securities, args.as_of, calendar, prices, reference,
                               eligible, base, source_complete=False)
    result['test_scope'] = '缓存样本接线检查；历史参照名单和15只样例股不是团队正式股票池'
    output = ROOT / 'output/news'
    output.mkdir(parents=True, exist_ok=True)
    save = lambda name, value: (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))
    extraction = result['extraction']
    coverage = extraction['coverage']
    save('pipeline-smoke.json', {
        'as_of':args.as_of, 'test_scope':result['test_scope'],
        'source_documents':len(articles), 'method':extraction['method'],
        'news_score_scale':NEWS_SCORE_SCALE,'news_score_range':[-1,1],
        'event_records':len(result['event_records']),
        'candidate_count':len(result['candidate_decisions']['selected']),
        'risk_actions':{symbol:record['action'] for symbol,record in result['risk_decisions'].items()},
        'data_status':extraction['data_status'],
        'coverage':{key:value for key,value in coverage.items() if not isinstance(value,list)},
        'issues':extraction['issues'], 'ranking':result['ranking'],
        'automatic_orders_sent':False, 'real_model_gateway_tested':False,
    })
    save('parameters-v1.json', parameter_manifest())

    # 单独输出虚构行情示例，便于说明“先支持、后转弱”。不混入真实研究样本。
    company = {'symbol': '600001', 'name': '示例股份'}
    title = '示例股份新签合同，占上年营收20%'
    article = {'document_id':'fictional-example','published_date':'2026-11-10','title':title}
    event = baseline_event(article, company)
    event.update(information_change='first_seen')
    events, _ = validate_events({'events':[event],'reviewed_document_ids':['fictional-example']},
                                [article], [company], '2026-11-11')
    sample_calendar = ['2026-11-10','2026-11-11','2026-11-12','2026-11-13']
    sample_prices = {('600001','2026-11-11'):{'pre_close':100,'close':103},
                     ('600001','2026-11-12'):{'pre_close':103,'close':98}}
    sample_reference = {d:{'pre_close':100,'close':100} for d in sample_calendar}
    sample = [score_event(events[0], sample_calendar, sample_prices, sample_reference, d)
              for d in sample_calendar[1:]]
    save('fictional-feedback-example.json', {'scope':'全部虚构；只说明时间边界和反馈更新','days':sample})
    print(json.dumps({'source_documents':len(articles),'method':result['extraction']['method'],
                      'review_events':len(result['event_records']),
                      'event_candidates':len(result['candidate_decisions']['selected']),
                      'risk_actions':len(result['risk_decisions']),
                      'ranking':result['ranking'], 'automatic_orders_sent':False,
                      'real_model_gateway_tested':False}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
