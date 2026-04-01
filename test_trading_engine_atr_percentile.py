import pandas as pd
from datetime import datetime

from execution.trading_engine import TradingEngine


def test_get_recent_atr_percentile_uses_batched_fetch(monkeypatch):
    calls = {'count': 0}

    def fake_fetch_recent_candles(count=200):
        calls['count'] += 1
        n = max(220, count)
        base = 1000.0
        closes = [base + i * 0.1 for i in range(n)]
        df = pd.DataFrame({'high': [c + 1.0 for c in closes], 'low': [c - 1.0 for c in closes], 'close': closes})
        df.index = pd.date_range('2025-01-01', periods=n, freq='15T')
        return df

    monkeypatch.setattr('data.data_fetcher.fetch_recent_candles', fake_fetch_recent_candles)

    # Avoid MT5 initialization in TradingEngine ctor
    monkeypatch.setattr(TradingEngine, 'connect', lambda self: True)
    monkeypatch.setattr(TradingEngine, 'load_symbol_info', lambda self: setattr(self, 'symbol_info', {'volume_min': 0.01, 'volume_max': 100.0}))

    # Prevent clipping for this test
    import config
    old_max = config.MAX_SL_PIPS
    config.MAX_SL_PIPS = 1000

    te = TradingEngine()
    val = te.get_recent_atr_percentile(period=10, percentile=90, atr_period=3)

    assert calls['count'] == 1, "Expected fetch_recent_candles to be called exactly once"
    assert val is not None and isinstance(val, (int, float))

    # restore
    config.MAX_SL_PIPS = old_max
