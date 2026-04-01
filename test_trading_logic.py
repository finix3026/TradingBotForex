import pandas as pd
import pytest
from datetime import datetime, timedelta

from main import XAUUSDTradingBot
import data.data_fetcher as data_fetcher
import execution.trading_engine as trading_engine
from config import MAX_DAILY_LOSS_PERCENT, FALLBACK_LOT_FACTOR


def make_candles(start_time, count, timeframe_minutes=15):
    times = [start_time + timedelta(minutes=timeframe_minutes * i) for i in range(count)]
    data = {
        'open': [1.0 + i * 0.1 for i in range(count)],
        'high': [1.1 + i * 0.1 for i in range(count)],
        'low': [0.9 + i * 0.1 for i in range(count)],
        'close': [1.05 + i * 0.1 for i in range(count)],
        'tick_volume': [100 for _ in range(count)],
        'spread': [1 for _ in range(count)],
        'real_volume': [100 for _ in range(count)]
    }
    df = pd.DataFrame(data, index=pd.to_datetime(times))
    return df


def test_market_buffer_appends(monkeypatch):
    bot = XAUUSDTradingBot()
    now = datetime.now().replace(second=0, microsecond=0) - timedelta(minutes=30)
    df1 = make_candles(now, 3)
    df2 = make_candles(now + timedelta(minutes=45), 2)

    monkeypatch.setattr('main.fetch_recent_candles', lambda count=200: df1)
    # Ensure we start with an empty buffer to avoid previous environment data
    bot.market_buffer = None
    bot.refresh_market_buffer()
    assert bot.market_buffer is not None
    first_len = len(bot.market_buffer)

    monkeypatch.setattr('main.fetch_recent_candles', lambda count=200: pd.concat([df1, df2]))
    bot.refresh_market_buffer()
    assert len(bot.market_buffer) >= first_len + len(df2)


def test_candle_close_sync_skips_open_candle(monkeypatch):
    bot = XAUUSDTradingBot()
    now = datetime.now().replace(second=0, microsecond=0)
    # Create 60 candles so buffer minimum size is satisfied; latest candle is current minute
    start = now - timedelta(minutes=15 * 59)
    df = make_candles(start, 60)

    monkeypatch.setattr('main.fetch_recent_candles', lambda count=200: df)
    # Force market open
    monkeypatch.setattr(trading_engine.trading_engine, 'force_market_open_check', lambda: True)

    bot.execute_trading_logic()
    # When the latest candle is still open we should skip and NOT mark it processed
    assert bot.last_processed_candle is None

def test_daily_kill_switch_triggers(monkeypatch):
    bot = XAUUSDTradingBot()
    now = datetime.now().replace(second=0, microsecond=0) - timedelta(minutes=30)
    start = now - timedelta(minutes=15 * 59)
    df = make_candles(start, 60)

    monkeypatch.setattr('main.fetch_recent_candles', lambda count=200: df)
    # Simulate account with a small balance so daily loss limit is triggered
    monkeypatch.setattr(trading_engine.trading_engine, 'get_account_info', lambda: {'balance': 1000.0, 'equity': 1000.0, 'profit': 0.0})
    # Force daily_pnl below threshold
    trading_engine.trading_engine.daily_pnl = -1000.0 * MAX_DAILY_LOSS_PERCENT - 10.0
    # Force market open
    monkeypatch.setattr(trading_engine.trading_engine, 'force_market_open_check', lambda: True)

    bot.execute_trading_logic()
    assert bot.disabled_for_day is True