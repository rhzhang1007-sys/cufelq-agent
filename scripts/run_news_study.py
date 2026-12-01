"""真实新闻结构研究、事件记忆与逐项参数敏感性；不下单、不声称策略收益。"""

import argparse
from dataclasses import asdict
from datetime import date
import json
import math
from pathlib import Path
import re
import statistics
import sys

from collect_news import write_json
from research_common import ROOT

sys.path.insert(0, str(ROOT / 'submission'))
from news import (aggregate_events, baseline_event, day, match_companies, score_event,
                  trial_parameters, validate_events, visible_articles)
from news import NEWS_SCORE_SCALE, parameter_manifest


def ranks(values):
    return [1 + sum(v < x for v in values) + (values.count(x) - 1) / 2 for x in values]


def correlation(x, y):
    if len(x) < 4 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    a, b = ranks(x), ranks(y)
    ma, mb = statistics.mean(a), statistics.mean(b)
    denominator = math.sqrt(sum((v - ma) ** 2 for v in a) * sum((v - mb) ** 2 for v in b))
    return sum((u - ma) * (v - mb) for u, v in zip(a, b)) / denominator if denominator else None


def study_saved_events(model_path, as_of, securities, calendar, prices, benchmark, market_label):
    """复用当前模型产物检查分数变化，不把它称为收益回测。"""
    model_path=model_path.resolve()
    if not model_path.is_relative_to(ROOT):
        raise ValueError('模型产物须位于本项目内。')
    cached=json.loads(model_path.read_text())
    selection=json.loads((model_path.parent/'selected-news.json').read_text())
    if not cached.get('real_model_response_received') or not isinstance(cached.get('raw_model_content'),dict):
        raise ValueError('没有已保存的真实模型JSON，规则降级不能作为本模式输入。')
    if selection.get('as_of') != str(as_of):
        raise ValueError('请使用固定新闻样本的研究截止日。')
    events,issues=validate_events(cached['raw_model_content'],selection['records'],securities,str(as_of))
    if issues or not events:
        raise ValueError('固定事件未通过校验或没有可研究事件：'+','.join(issues))
    trials=[]
    for name,parameters in trial_parameters():
        scored=[score_event(e,calendar,prices,benchmark,str(as_of),parameters) for e in events]
        trials.append({'name':name,'parameters':asdict(parameters),'scores':[
            {key:e[key] for key in ['symbol','name','importance','age','news_score','base_score','score_scale','market_feedback']}
            for e in scored]})
    output=ROOT/'output/news';output.mkdir(parents=True,exist_ok=True)
    missing=sorted({e['name'] for t in trials for e in t['scores'] if e['market_feedback']['status']=='MISSING_PRICE'})
    payload={'mode':'saved_fulltext_llm_score_sensitivity','as_of':str(as_of),
             'input_model_result':str(model_path.relative_to(ROOT)),'events':len(events),
             'news_score_scale':NEWS_SCORE_SCALE,'news_score_range':[-1,1],
             'model_called_this_run':False,'semantic_review_complete':False,
             'portfolio_backtest':False,'strategy_returns_computed':False,
             'missing_price_companies':missing,'reference':market_label,'trials':trials}
    write_json(output/'parameter-trials.json',payload)
    write_json(output/'parameters-v1.json',parameter_manifest())
    descriptions={'baseline':'默认参数','reaction_off':'仅关闭新闻分反馈系数','reaction_1_session':'只观察1日',
                  'threshold_0.5pct':'阈值改为0.5个百分点','threshold_2pct':'阈值改为2个百分点',
                  'half_life_1':'半衰期改为1日','half_life_3':'半衰期改为3日'}
    names=[e['name'] for e in trials[0]['scores']]
    lines=['# 新闻参数检查报告','',f'研究截止：{as_of}。复用已保存的{len(events)}条全文事件，本次不调用模型。',
           '**本报告检查参数怎样改变新闻分，不计算策略收益，不能据此选择最赚钱的参数。**',
           '新闻分统一为[-1,1]。模型原始JSON不修改；按当前规则重新核对并评分。','',
           '| 配置 | 只改变什么 | '+' | '.join(names)+' |',
           '| --- | --- | '+' | '.join('---:' for _ in names)+' |']
    for trial in trials:
        lines.append('| '+trial['name']+' | '+descriptions[trial['name']]+' | '+
                     ' | '.join(f'{e["news_score"]:+.4f}' for e in trial['scores'])+' |')
    lines += ['', '模型标签仍待人工核对；某个参数让分数变大，不代表效果更好。',
              'reaction_off只停用新闻分的价格反馈系数，仍保留反馈状态记录；不代表整个策略不再使用行情。',
              '缺少完整反馈行情的公司：'+('、'.join(missing) if missing else '本批无缺失')+'。',
              '缺行情时保留未修正分和MISSING_PRICE标记，不伪造市场表现。',
              '参照：'+market_label+'。','',
              '完整历史回测需要接好股票池、因子、组合与账户回放，记录成交、费用、收益、回撤和换手。',
              '本报告没有这些交易结果。','']
    (output/'参数检查报告.md').write_text('\n'.join(lines))
    print(f'复用{len(events)}条当前全文事件，完成{len(trials)}组分数检查；新闻分范围[-1,1]。')
    print('结果：output/news/参数检查报告.md；没有调用模型，没有计算策略收益。')
    if missing:
        print('反馈行情不完整：'+'、'.join(missing)+'。')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True)
    parser.add_argument('--events',type=Path,help='复用全文模型news-result.json；不重新调用模型')
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.is_relative_to(ROOT):
        parser.error('数据应位于本项目内。')
    load = lambda name: json.loads((source / name).read_text())
    securities = load('securities.json')['records']
    selected = set(load('price-manifest.json')['selected_symbols'])
    companies = [s for s in securities if s['symbol'] in selected]
    articles = []
    for path in sorted((source / 'headers').glob('*.json')):
        articles += json.loads(path.read_text())['records']
    articles = visible_articles(articles, args.as_of)
    calendar = sorted({r['cal_date'] for r in load('calendar.json')['records']
                       if r['exchange'] == 'SSE' and str(r['is_open']) == '1'})
    prices = {(r['symbol'], r['trading_date']): r for r in load('stock_daily.json')['records']}
    market_metadata = load('market_reference.json')
    benchmark = {r['trading_date']: r for r in market_metadata['records']}
    if args.events is not None:
        return study_saved_events(args.events,args.as_of,securities,calendar,prices,benchmark,market_metadata['label'])
    potential, multi, no_match, raw_events = 0, 0, 0, []
    for article in articles:
        hits = match_companies(article, securities)
        if not hits:
            no_match += 1
        else:
            potential += 1
            multi += len(hits) > 1
        if len(hits) == 1 and hits[0]['symbol'] in selected:
            raw_events.append(baseline_event(article, hits[0]))
    # 本地廉价规则基线分片验证，避免把32项LLM输出上限误作整个研究样本上限。
    events, issues = [], []
    by_id = {a['document_id']: a for a in articles}
    for start in range(0, len(raw_events), 32):
        chunk = raw_events[start:start + 32]
        used = [by_id[e['document_id']] for e in chunk]
        valid, errors = validate_events({'events': chunk, 'reviewed_document_ids': list({e['document_id'] for e in chunk})},
                                       used, securities, args.as_of)
        events += valid; issues += errors
    write_json(source / 'event-memory.json', {'as_of': str(args.as_of),
        'analysis_method': 'rule_title_baseline', 'real_model_gateway_tested': False,
        'events': events, 'issues': issues, 'scope': '研究样例；原始方向与市场反馈分开，不在Agent实例中持久化'})
    output = ROOT / 'output/news'
    output.mkdir(parents=True, exist_ok=True)
    trials, timelines = [], {}
    rating_days = [d for d in calendar if min(a['published_date'] for a in articles) < d <= str(args.as_of)]
    for name, parameters in trial_parameters():
        timeline, grouped_labels, response_counts = [], {}, {}
        for rating in rating_days:
            scored = [score_event(e, calendar, prices, benchmark, rating, parameters)
                      for e in events if e['published_date'] < rating]
            rows = aggregate_events(scored)
            timeline.append({'as_of': rating, 'events': scored, 'stocks': rows})
            next_days = [d for d in calendar if d > rating]
            target = next_days[0] if next_days else None
            if target and target < str(args.as_of) and target in benchmark:
                market = benchmark[target]['close'] / benchmark[target]['pre_close'] - 1
                pairs = []
                for row in rows:
                    bar = prices.get((row['symbol'], target))
                    if bar and bar['pre_close'] and row['news_score'] != 0:
                        pairs.append((row['news_score'], bar['close'] / bar['pre_close'] - 1 - market))
                grouped_labels[rating] = pairs
            for event in scored:
                status = event['market_feedback']['status']
                response_counts[status] = response_counts.get(status, 0) + 1
        ics = [correlation([x for x,y in pairs], [y for x,y in pairs]) for pairs in grouped_labels.values()]
        ics = [value for value in ics if value is not None]
        trials.append({'name': name, 'parameters': asdict(parameters), 'rating_days_with_labels': len(grouped_labels),
                       'stock_day_labels': sum(len(pairs) for pairs in grouped_labels.values()),
                       'mean_daily_rank_correlation': statistics.mean(ics) if ics else None,
                       'response_counts': response_counts,
                       'interpretation': '少量日期的事后敏感性观察；不选最优，不是交易收益'})
        timelines[name] = timeline
    write_json(output / 'parameter-trials.json', {'news_publication_dates': sorted({e['published_date'] for e in events}),
        'evaluation': '次一交易日横截面收益标签；不模拟成交、费用或T+1持仓，不是策略业绩',
        'trials': trials})
    write_json(output / 'event-timelines.json', {'benchmark': market_metadata['label'], 'trials': timelines})

    # 公开补读正文只用于结构理解。网页历史版本未经核实，不混入标题版参数对比。
    enriched = load('public-research-bodies.json')['records'] if (source / 'public-research-bodies.json').exists() else []
    reviewed = []
    for article in enriched:
        if not article.get('content'):
            continue
        hits = match_companies(article, securities)
        if len(hits) == 1:
            raw = baseline_event(article, hits[0])
            valid, _ = validate_events({'events': [raw], 'reviewed_document_ids': [article['document_id']]},
                                       [article], securities, args.as_of)
            reviewed += valid
    write_json(source / 'body-research-events.json', {'events': reviewed,
        'scope': '公开网页补读只用于结构研究，非历史模型预测验证'})
    report = [
        '# 初步新闻研究结果', '',
        f'研究截止：{args.as_of}。已完成真实取数、正文结构阅读、新闻模块原型和7组逐项参数检查。', '',
        '**目前不是完整交易策略，也没有证明新闻因子能赚钱。本次研究使用标题规则基线，没有调用模型；自带模型的独立验证状态以最新人工核对结果为准。**', '',
        '## 取得了什么', '',
        f'- 11月10日源新闻1017条，全部保留；11月11日源新闻2059条，按文档键稳定采样1200条，共保留{len(articles)}条。',
        '- 11月12日和13日的课程新闻查询返回空。课程正文接口在有数据日期仍返回 DATA_STREAM_INTERRUPTED。',
        f'- 按原链接补读了{len(reviewed)}篇公开正文，仅作本地结构研究，不能当作课程正文接口已经修复。',
        f'- 取得{len(companies)}家样例股票日线；官方中证500指数只到11月11日。',
        f'- 市场参照采用：{market_metadata["label"]}。每天有499—500只有效股票，最低完整度要求90%；没有把它冒充官方指数。',
        f'- 标题潜在匹配到证券名称的有{potential}条，其中{multi}条涉及多个名称；{no_match}条未匹配。名称出现不代表新闻直接影响该公司。',
        f'- 样例股票单公司标题形成{len(events)}条规则事件。多公司汇总、程序通知与语义不明确的材料保留弃权或中性。', '',
        '## 真实新闻带来的修改', '',
        '| 情况 | 从实际材料学到什么 | 当前处理 |',
        '| --- | --- | --- |',
        '| 三孚新科首次回购 | 已实施，但只占总股本0.07% | 保留正向线索，正文研究版限制为低等级；不把首次实施自动等同于重大利好 |',
        '| 永贵电器合同 | 实际签订，但履约有条件，影响涉及当年及未来年度 | 记录订单事实，不把合同全额直接当作当期新增收入 |',
        '| 圣诺生物退款 | 新增信息是退货退款和利润影响；FDA禁令是此前事项 | 拆开新进展与旧背景，记录负向影响，不因一个标题自动封禁 |',
        '| 安杰思不减持 | 承诺涉及即将解禁的股份 | 保留供给压力缓解与解禁背景，不读成已经增持 |',
        '| 浩瀚深度终止减持 | 已发生部分减持，剩余计划终止 | 不误判为新增减持，也不忽略已经发生的减持 |',
        '| H股回购 | 同一发行人不等于同一交易股份 | 标记H股事项，不称为A股已回购 |',
        '| 业绩说明会、券商观点、公告精选 | 并非全部都是新的个股经营事实 | 区分程序信息、分析评论、多公司材料；不统一打正负高分 |', '',
        '## 初始判断与市场反馈分别保存', '',
        '每条事件保留初始方向、原文依据、发布日期和原始等级。价格反馈另存状态与修正系数。只使用研究时点之前完整收盘的行情；不会用同日尚未收盘数据，也不会改写早先的判断。', '',
        '部分原文日期早于课程数据日期。当前按课程可用日期保守处理，所以这里观察的是课程数据首次可用后的表现，不保证覆盖市场对原文首发的即时反应；不能据此断言消息未被市场消化。', '',
        '默认观察新闻日期后第一个可用交易日起、已经完成的最多3个交易日。以个股累计涨跌减去等权参照累计涨跌判断相对表现。差值达到1个百分点时才记为支持或相反；中间区间记为暂不明确。', '',
        '暂定支持时乘1.10，相反时乘0.70；不明确或缺数据时不修正。原始方向不会因此反转。此规则是待验证假设，支持也可能意味着价格已反映消息，不是继续上涨的证明。', '',
        '| 正文研究样例 | 初始方向 | 初始正文等级 | 首日相对表现 | 多日反馈 |',
        '| --- | --- | ---: | ---: | --- |',
    ]
    status_text = {'SUPPORTED': '与原始方向一致', 'CONTRADICTED': '与原始方向相反',
                   'INCONCLUSIVE': '暂不明确', 'MISSING_PRICE': '行情不足', 'NOT_READY': '尚未可观察'}
    for event in reviewed:
        first = next(d for d in calendar if d > event['published_date'])
        after = next(d for d in calendar if d > first)
        one = score_event(event, calendar, prices, benchmark, after)
        last = score_event(event, calendar, prices, benchmark, str(args.as_of))
        value = one['market_feedback']['excess_return']
        direction = {1: '正向', -1: '负向', 0: '未明确'}[event['direction']]
        reaction = status_text[last['market_feedback']['status']]
        report.append(f'| {event["name"]} | {direction} | {last["importance"]} | '
                      + (f'{value:+.2%}' if value is not None else '缺数据') + f' | {reaction} |')
    report += ['',
        '注意：相对表现不能证明新闻真假或价格变化的原因。普通负面、模型怀疑与新闻缺失仅作提示或中性降级，不自动禁买；上游给出的客观禁止交易名单和统一风控约束仍然有效。', '',
        '## 参数逐项检查', '',
        '| 配置 | 改变什么 | 有标签的股票日数 | 日均排名相关性 |',
        '| --- | --- | ---: | ---: |']
    descriptions = {'baseline': '默认：半衰期2日、阈值1%、观察最多3日', 'reaction_off': '仅关闭新闻分反馈系数',
                    'reaction_1_session': '只把观察窗口改为1日', 'threshold_0.5pct': '只把阈值改为0.5%',
                    'threshold_2pct': '只把阈值改为2%', 'half_life_1': '只把半衰期改为1日',
                    'half_life_3': '只把半衰期改为3日'}
    for trial in trials:
        value = trial['mean_daily_rank_correlation']
        report.append(f'| {trial["name"]} | {descriptions[trial["name"]]} | {trial["stock_day_labels"]} | '
                      + (f'{value:.3f}' if value is not None else '样本不足') + ' |')
    report += ['',
        '排名相关性只观察已知评分与后续收益标签的排序关系，没有模拟实际下单、手续费或T+1持有收益。样例公司为有意选取，新闻只有两个发布日期，股票日观测也不独立；本轮不选择最优参数、不做收益有效性结论。', '',
        '六因子实际分数尚未接入。新闻分统一[-1,1]，暂定综合分=因子分+0.30×新闻分，新闻调整最多±0.30；没有伪造因子分来检验。0.2/0.3/0.4可作为以后单参数试验，本轮未比较。', '',
        '## 已实现与尚未完成', '',
        '- 已实现：取数脚本、证据校验、可弃权的规则降级、独立突发/观察后候选入口、跨日反馈和关注等级、固定新闻风险动作、六因子合成接口与参数清单。',
        '- 本研究未做：真实模型对本批材料的完整分析、可靠的全面语义去重、全部事件规模校准、队友模块合并及正式历史成交回放。',
        '- 主Agent仍为HOLD。没有把本次样本直接接入买卖，也没有向GitHub推送。',
        '- 线上跨日记忆通过滚动新闻和历史行情重建；本地 event-memory.json 不等于线上沙箱能跨日读写文件。', '',
        '可参考[FinAgent的反思模块](https://arxiv.org/html/2402.18485v2)和[FinMem对训练/测试观察的区分](https://arxiv.org/html/2311.13743v2)：本项目只采用已经发生的市场反馈，不使用训练示例中的未来价格来做历史决策。', '',
        '本文件、事件记录、原始新闻和行情只留本机。共享说明与代码见 docs/开发与验证.md。', '']
    report_text = '\n'.join(report)
    for event in reviewed:
        label = '| ' + event['name'] + ' |'
        url = event.get('url', '').replace('http://', 'https://', 1)
        if url:
            report_text = report_text.replace(label, '| [' + event['name'] + '](' + url + ') |')
    (output / '初步新闻研究结果.md').write_text(report_text)
    write_json(output / 'study-summary.json', {'articles': len(articles), 'events': len(events),
        'body_research_cases': len(reviewed), 'selected_companies': len(companies),
        'real_model_gateway_tested': False, 'trials': len(trials), 'issues': issues})
    print(f'样本{len(articles)}条，事件{len(events)}条，正文研究{len(reviewed)}例；完成{len(trials)}组参数观察。')
    print('结果：output/news/初步新闻研究结果.md。未做策略收益或最优参数结论。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
