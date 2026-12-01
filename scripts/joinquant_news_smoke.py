# -*- coding: utf-8 -*-
"""粘贴到聚宽Python3策略：仅读取单日新闻样例并打印，不下单。"""

from jqdata import *
import json
import math


def news_rows_for_day(snapshot, trading_date):
    if (snapshot.get('schema_version') != 1 or
            snapshot.get('purpose') != 'news_file_connection_test' or
            snapshot.get('news_score_scale') != 'signed_unit_interval' or
            snapshot.get('allow_trading') is not False):
        raise ValueError('新闻接入样例版本或用途不匹配')
    # 既不提前使用未来数据，也不把单日分数无限沿用到后续日期。
    if str(trading_date) != snapshot['valid_for_trading_date']:
        return []
    rows = snapshot['rows']
    for row in rows:
        value = row['news_score']
        if type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError('新闻分必须位于[-1,1]')
        if any(day >= str(trading_date) for day in row.get('feedback_sessions', [])):
            raise ValueError('反馈只能使用该交易日以前的完整行情')
    return rows


def initialize(context):
    set_benchmark('000905.XSHG')
    g.news_snapshot = json.loads(read_file('news_snapshot.json'))
    run_daily(check_news_file, time='09:35')
    log.info('新闻文件接入检查：只打印，不发送买卖指令。')


def check_news_file(context):
    today = str(context.current_dt.date())
    rows = news_rows_for_day(g.news_snapshot, today)
    if not rows:
        log.info('NEWS_DATE_NOT_COVERED：' + today + '，本样例不提供该日信号。')
        return
    for row in rows:
        log.info('NEWS_READ_OK %s score=%+.6f risk=%s feedback=%s' % (
            row['joinquant_symbol'], row['news_score'], row['risk_action'],
            ','.join(row['feedback_status'])))
    log.info('NEWS_CONNECTION_TEST_OK：%d只。未下单，不能用本次收益评价策略。' % len(rows))
