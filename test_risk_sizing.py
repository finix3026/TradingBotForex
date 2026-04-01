import pytest
from execution.trading_engine import trading_engine


def test_calculate_dynamic_risk_uses_account_balance(monkeypatch):
    # Setup: 1) force ATR to 25, 2) set account balance to 1000, 3) set config constants
    monkeypatch.setattr(trading_engine, 'get_atr', lambda: 25)
    monkeypatch.setattr(trading_engine, 'get_account_info', lambda: {'balance': 1000.0, 'equity': 1000.0, 'profit': 0.0})
    # Ensure pip value is consistent for test
    monkeypatch.setattr(trading_engine, 'get_pip_value', lambda: 1.0)

    # Calculate: risk_percent=1% -> risk_amount = $10
    # SL = 25 pips, PIP_VALUE=1 => lot = 10 / (25*1) = 0.4
    lot, sl, tp = trading_engine.calculate_dynamic_risk(confidence=0.2, lot_size_factor=1.0)

    assert sl == 25
    assert tp == pytest.approx(25 * 2.5)
    assert lot == pytest.approx(0.4, rel=1e-2)
