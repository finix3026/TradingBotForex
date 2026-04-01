from backtesting.backtest_engine import BacktestEngine
import pandas as pd
import numpy as np
import config


def make_spiky_df(length=30, base_price=100.0, small_range=0.1, spike_index=25, spike_range=10.0):
    highs = []
    lows = []
    closes = []
    price = base_price
    for i in range(length):
        if i == spike_index:
            high = price + spike_range / 2
            low = price - spike_range / 2
        else:
            high = price + small_range / 2
            low = price - small_range / 2
        close = (high + low) / 2
        highs.append(high)
        lows.append(low)
        closes.append(close)
        price = close + 0.01  # slight drift
    df = pd.DataFrame({'high': highs, 'low': lows, 'close': closes})
    return df


def test_atr_smoothing_reduces_spike():
    df = make_spiky_df()
    engine = BacktestEngine(initial_balance=10000)
    # ensure smoothing off -> raw ATR
    old_smooth = config.ATR_SMOOTH
    try:
        config.ATR_SMOOTH = False
        raw_atr = engine.get_atr(df, idx=len(df)-1)
        config.ATR_SMOOTH = True
        config.ATR_SMOOTH_METHOD = 'ema'
        config.ATR_SMOOTH_PERIOD = 3
        smooth_atr = engine.get_atr(df, idx=len(df)-1)
        assert smooth_atr <= raw_atr
    finally:
        config.ATR_SMOOTH = old_smooth


def test_pip_size_and_pnl_scaling():
    engine = BacktestEngine(initial_balance=100000, pip_size=0.1, pip_value=2.0)
    # Open a position with explicit volume
    position = engine.simulate_trade(signal=1, confidence=0.5, timestamp=None, price=100.0, volume=1.0, df=None, idx=None)
    assert position is not None
    # Close with price increase of 1.0 (10 pips at pip_size=0.1)
    result = engine.close_position(position, 101.0, None, close_reason="TEST")
    expected_pnl = (1.0 / 0.1) * 1.0 * 2.0 * position['volume']
    assert abs(result['pnl'] - expected_pnl) < 1e-6
