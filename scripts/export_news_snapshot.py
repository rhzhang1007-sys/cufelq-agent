"""复用已保存的真实模型结果，导出聚宽读文件小样例；不联网、不下单。"""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'submission'))
from news import aggregate_events, score_event, validate_events
from news import NEWS_SCORE_SCALE, NewsParameters, VERSION
from news import build_news_risk_decisions


def joinquant_symbol(symbol):
    if not isinstance(symbol, str) or len(symbol) != 6 or not symbol.isascii() or not symbol.isdigit():
        raise ValueError('INVALID_SIX_DIGIT_SYMBOL')
    # 当前样例只覆盖沪深A股。北交所需独立核对聚宽支持范围，不能猜后缀。
    if symbol.startswith(('60', '68')):
        return symbol + '.XSHG'
    if symbol.startswith(('00', '30')):
        return symbol + '.XSHE'
    raise ValueError('UNSUPPORTED_EXCHANGE_FOR_SAMPLE')


def build_snapshot(model, selection, securities, calendar, prices, reference, as_of):
    as_of = str(date.fromisoformat(str(as_of)))
    if selection.get('as_of') != as_of:
        raise ValueError('CUTOFF_MISMATCH_DO_NOT_BACKDATE_SAVED_EXTRACTION')
    if not model.get('real_model_response_received') or not isinstance(model.get('raw_model_content'), dict):
        raise ValueError('REAL_SAVED_MODEL_RESULT_REQUIRED')
    events, issues = validate_events(model['raw_model_content'], selection['records'], securities, as_of)
    if issues or not events:
        raise ValueError('EVENT_VALIDATION_FAILED:' + ','.join(issues))
    scored = [score_event(event, calendar, prices, reference, as_of) for event in events]
    risks = build_news_risk_decisions(events, as_of)
    rows = []
    for stock in aggregate_events(scored, risks):
        symbol = stock['symbol']
        risk = risks.get(symbol, {})
        related = [e for e in scored if e['symbol'] == symbol]
        rows.append({
            'symbol': symbol, 'joinquant_symbol': joinquant_symbol(symbol),
            'news_score': stock['news_score'],
            'risk_action': risk.get('action', 'NONE'), 'block_new': risk.get('block_new', False),
            'news_max_weight': risk.get('max_weight') if risk.get('action') in
                ('CAP_POSITION', 'NO_INCREASE', 'EXIT_WHEN_SELLABLE') else None,
            'event_count': len(related),
            'feedback_status': sorted({e['market_feedback']['status'] for e in related}),
            'feedback_sessions': sorted({d for e in related for d in e['market_feedback']['observed_sessions']}),
        })
    return {
        'schema_version': 1, 'purpose': 'news_file_connection_test',
        'valid_for_trading_date': as_of, 'news_score_scale': NEWS_SCORE_SCALE,
        'parameters_version': VERSION, 'news_parameters': vars(NewsParameters()),
        'allow_trading': False, 'historical_research_fixture': True,
        'full_market_coverage': False, 'semantic_review_complete': False,
        'candidate_selection_computed': False,
        'source_result_generated_at': model.get('time'),
        'selected_documents': len(selection['records']), 'validated_events': len(events),
        'rows': rows,
        'limitations': [
            '仅为已有少量事件的单日研究样例，不是完整历史新闻因子库。',
            '只在valid_for_trading_date使用；不能回填此前日期或自动延用以后日期。',
            '未列出股票表示本样例没有提供其评审结果，不能据此认定没有新闻或风险。',
            '未识别新闻候选：缺少本次合格池和基础池输入，不以空列表冒充零候选结论。',
            '正文、模型密钥和账号不包含在此文件；本样例不产生交易指令。',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/news-study/20261118-nonempty')
    parser.add_argument('--events', type=Path, default=ROOT / 'output/news/manual-verification/news-result.json')
    parser.add_argument('--as-of', type=date.fromisoformat, default=date(2026, 11, 18))
    parser.add_argument('--out', type=Path, default=ROOT / 'output/news/joinquant/news_snapshot.json')
    args = parser.parse_args()
    for path in (args.source, args.events, args.out):
        if not path.resolve().is_relative_to(ROOT):
            parser.error('输入和产物须位于本项目内。')
    load = lambda path: json.loads(path.read_text(encoding='utf-8'))
    source = args.source
    calendar = sorted({r['cal_date'] for r in load(source / 'calendar.json')['records']
                       if r['exchange'] == 'SSE' and str(r['is_open']) == '1'})
    snapshot = build_snapshot(
        load(args.events), load(args.events.with_name('selected-news.json')),
        load(source / 'securities.json')['records'], calendar,
        {(r['symbol'], r['trading_date']): r for r in load(source / 'stock_daily.json')['records']},
        {r['trading_date']: r for r in load(source / 'market_reference.json')['records']},
        args.as_of,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已导出{len(snapshot["rows"])}只股票的单日接入样例：{args.out.relative_to(ROOT)}')
    print('没有联网、调用模型或下单；不是完整历史回测输入。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
