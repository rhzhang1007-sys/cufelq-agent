"""虚构股池数据，仅用于验证流程与边界，不是课程数据或业绩。"""

from datetime import date, timedelta
import math

import pandas as pd


class FixtureResult:
    def __init__(self, frame):
        self.frame = frame

    def iter_batches(self):
        yield self.frame.copy()


class FixtureData:
    def __init__(self, count=6):
        self.requests = []
        self.symbols = [f"{600000+i:06d}" for i in range(count)]
        days = [date(2026, 1, 1) + timedelta(days=i) for i in range(365)]
        self.sessions = [d for d in days if d.weekday() < 5]
        self.frames = {
            "reference.market.trading_calendar": pd.DataFrame([
                dict(exchange="SSE", cal_date=d, is_open="1") for d in self.sessions]),
            "reference.stock.securities": pd.DataFrame([
                dict(symbol=s, name=f"虚构公司{i}", listing_start_date=date(2020, 1, 1), listing_end_date=None)
                for i, s in enumerate(self.symbols)]),
            "reference.stock.index_universe_daily": pd.DataFrame([
                dict(symbol=s, trading_date=d, is_csi500="1") for d in (date(2026, 9, 30), date(2026, 10, 30))
                for s in self.symbols]),
        }
        self.frames["market.index.daily_bars"] = pd.DataFrame([
            dict(symbol="000905", trading_date=d, close=100 * (1 + .008 * math.sin(j)), pre_close=100.)
            for j, d in enumerate(self.sessions)])
        bars, factors, flows = [], [], []
        for i, s in enumerate(self.symbols):
            price = 10.0
            for j, d in enumerate(self.sessions):
                price *= 1 + .003 + (.001 + .004 * i / max(1, count-1)) * math.sin(j)
                bars.append(dict(symbol=s, trading_date=d, close=price, amount=1_000_000.0))
                factors.append(dict(symbol=s, trading_date=d, adjustment_factor=1.0))
                flows.append(dict(symbol=s, trading_date=d, net_mf_amount=float(100+i*100)))
        self.frames["market.stock.daily_bars"] = pd.DataFrame(bars)
        self.frames["market.stock.adjustment_factors"] = pd.DataFrame(factors)
        self.frames["market.stock.moneyflow_daily"] = pd.DataFrame(flows)
        income = []
        for i, s in enumerate(self.symbols):
            for period, revenue in ((date(2024, 9, 30), 75.), (date(2024, 12, 31), 100.),
                                    (date(2025, 9, 30), 75.), (date(2025, 12, 31), 100.),
                                    (date(2026, 9, 30), 75. + (i-1)*10.)):
                declared = period + timedelta(days=30 if period.month == 9 else 100)
                income.append(dict(Stkcd=s, Accper=period, Typrep="A", DeclareDate=declared.isoformat(),
                                   IfCorrect="0", B001100000=str(revenue), B002000101=str(revenue/10)))
        self.frames["fundamental.csmar.income_statement"] = pd.DataFrame(income)

    def query(self, request):
        self.requests.append(request)
        frame = self.frames[request.resource_id].copy()
        if request.resource_id.startswith("fundamental."):
            assert request.symbols is None, "财务资源不允许symbols"
            date_field = "Accper"
        elif request.resource_id.startswith("text.news."):
            assert request.symbols is None, "新闻资源不允许symbols"
            date_field = "published_date"
        else:
            date_field = "trading_date"
        if request.start_date is not None:
            frame = frame[(frame[date_field] >= request.start_date) & (frame[date_field] <= request.end_date)]
        if request.symbols is not None:
            frame = frame[frame.symbol.isin(request.symbols)]
        return FixtureResult(frame.loc[:, list(request.fields)].reset_index(drop=True))
