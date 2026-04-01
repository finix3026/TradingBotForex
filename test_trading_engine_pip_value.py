from execution.trading_engine import TradingEngine

class FakeInfo:
    def __init__(self):
        self.point = 0.01
        self.digits = 2
        self.spread = 10
        self.trade_mode = 4
        self.volume_min = 0.01
        self.volume_max = 100.0
        self.volume_step = 0.01
        self.margin_initial = 0.0
        self.margin_maintenance = 0.0
        self.trade_tick_value = 0.01
        self.trade_tick_size = 0.01
        # optional contract size
        self.trade_contract_size = 100.0


def test_pip_value_derived_from_tick():
    engine = TradingEngine()
    # Monkeypatch mt5.symbol_info to return FakeInfo
    import execution.trading_engine as te
    class FakeMT5:
        @staticmethod
        def symbol_info(sym):
            return FakeInfo()
    te.mt5 = FakeMT5
    ok = engine.load_symbol_info()
    assert ok
    # Expect pip_size = 0.01 and pip_value derived (tick_value * pip_size/tick_size => 0.01)
    assert engine.get_pip_size() == 0.01
    assert abs(engine.get_pip_value() - 0.01) < 1e-9
