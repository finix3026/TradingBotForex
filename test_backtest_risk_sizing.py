from backtesting.backtest_engine import BacktestEngine


def test_backtest_risk_sizing():
    engine = BacktestEngine(initial_balance=1000)
    atr = 25
    # With RISK_PER_TRADE_PERCENT = 0.01 and PIP_VALUE = 1,
    # risk_amount = 1000 * 0.01 = 10
    # lot = 10 / (300 * 1) = 0.033... (min SL is enforced to 300 pips)
    lot, sl, tp = engine.calculate_dynamic_risk(confidence=0.2, atr=atr, balance=engine.balance)

    assert sl == 300
    assert tp == 750
    assert lot == 0.03
