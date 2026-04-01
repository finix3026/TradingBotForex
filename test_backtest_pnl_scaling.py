from backtesting.backtest_engine import BacktestEngine


def test_pnl_scaling_for_one_lot():
    engine = BacktestEngine(initial_balance=1_000_000)
    # Use large balance so sizing will cap at 1.0 lot
    position = engine.simulate_trade(signal=1, confidence=0.5, timestamp=None, price=100.0, volume=None, df=None, idx=None)
    assert position is not None
    # Close with price + 1.0 (one price unit = 100 pips)
    trade = engine.close_position(position, 101.0, None, close_reason="TEST")
    # Expected pnl = price_diff(1.0) * 100 (pips per price unit) * PIP_VALUE(1) * volume(1.0) = 100
    assert trade['pnl'] == 1.0 * 100 * 1.0 * position['volume']
