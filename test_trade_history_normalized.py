from datetime import datetime

from execution.trading_engine import TradingEngine


class FakeDeal:
    def __init__(self, symbol, profit, ticket=1):
        self.symbol = symbol
        self.profit = profit
        self.ticket = ticket
        self.time = int(datetime.now().timestamp())


def test_get_trade_history_normalized(monkeypatch):
    def fake_history_deals_get(start, end):
        return [FakeDeal('XAUUSD', 1.25), FakeDeal('XAUUSD', -0.5)]

    # Patch the underlying mt5 call used in the trading engine
    monkeypatch.setattr('execution.trading_engine.mt5.history_deals_get', fake_history_deals_get)
    # Avoid MT5 init
    monkeypatch.setattr(TradingEngine, 'connect', lambda self: True)
    monkeypatch.setattr(TradingEngine, 'load_symbol_info', lambda self: setattr(self, 'symbol_info', {'volume_min': 0.01, 'volume_max': 100.0}))

    te = TradingEngine()
    deals = te.get_trade_history()

    assert isinstance(deals, list)
    assert 'profit' in deals[0] and 'pnl' in deals[0]
    assert abs(sum(d['profit'] for d in deals) - 0.75) < 1e-8

    # Test update_daily_pnl uses normalized values
    monkeypatch.setattr(te, 'get_trade_history', lambda start_date=None, end_date=None: [{'profit': 1.0}, {'profit': 2.0}])
    te.update_daily_pnl()
    assert te.daily_pnl == 3.0
