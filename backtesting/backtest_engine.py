"""
Backtesting engine for XAUUSD AI trading bot
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging
import warnings
import time
warnings.filterwarnings('ignore')

from config import *
from features.feature_engineer import feature_engineer
from models.ml_model import ml_model

logger = logging.getLogger(__name__)

class BacktestEngine:
    def __init__(self, initial_balance=BACKTEST_INITIAL_BALANCE, pip_size=PIP_SIZE, pip_value=PIP_VALUE):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.equity = initial_balance
        self.peak_equity = initial_balance  # Track peak equity
        self.max_drawdown_pct = 0.07       # 7% max drawdown
        self.positions = []
        self.trades = []
        self.daily_returns = []
        self.performance_metrics = {}
        # Symbol-specific parameters for backtests
        self.pip_size = pip_size
        self.pip_value = pip_value
        # Backtest volume constraints (mirror trading engine's symbol constraints)
        self.volume_min = 0.01
        self.volume_max = LOT_SIZE if LOT_SIZE is not None else 1.0
        self.volume_step = 0.01
        
    def reset_backtest(self):
        """Reset backtest state"""
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.positions = []
        self.trades = []
        self.daily_returns = []
        self.performance_metrics = {}

    def get_pip_size(self):
        """Return pip size for the current symbol (price units per pip)."""
        try:
            if self.pip_size is not None:
                return float(self.pip_size)
            return PIP_SIZE
        except Exception:
            return PIP_SIZE

    def get_pip_value(self):
        """Return USD per pip per 1.0 lot for the symbol (fallback: config)."""
        try:
            if self.pip_value is not None:
                return float(self.pip_value)
            return PIP_VALUE
        except Exception:
            return PIP_VALUE

    def sync_symbol_params_from_mt5(self):
        """Best-effort sync of pip size/value from MT5 symbol metadata for consistency with live."""
        try:
            import MetaTrader5 as mt5
        except Exception:
            return
        try:
            if not mt5.initialize():
                return
            info = mt5.symbol_info(SYMBOL)
            if info is None:
                mt5.shutdown()
                return

            # Update pip size from symbol point when available.
            try:
                point = float(info.point)
                if point > 0 and abs(point - float(self.pip_size)) > 1e-12:
                    logger.warning(
                        f"Backtest pip_size mismatch detected. config={self.pip_size}, symbol_point={point}. Using symbol point."
                    )
                    self.pip_size = point
            except Exception:
                pass

            # Update pip value from symbol tick value when available.
            try:
                tick_value = getattr(info, 'trade_tick_value', None) or getattr(info, 'tick_value', None)
                tick_size = getattr(info, 'trade_tick_size', None) or getattr(info, 'tick_size', None) or info.point
                if tick_value is not None and tick_size not in (None, 0):
                    self.pip_value = float(tick_value) * (float(self.pip_size) / float(tick_size))
            except Exception:
                pass
        finally:
            try:
                mt5.shutdown()
            except Exception:
                pass

    def get_recent_swing(self, df, idx, direction, lookback=5):
        """Get recent swing low (BUY) or swing high (SELL) for structural SL placement."""
        if df is None or idx is None:
            return None
        start = max(0, idx - lookback)
        window = df.iloc[start:idx]
        if window.empty:
            return None
        if direction == 'BUY':
            return window['low'].min()
        return window['high'].max()
    
    def get_atr(self, df, idx, period=14):
        """Calculate ATR (Average True Range) for the given index in the DataFrame and return it in pips."""
        if idx < period:
            return 10  # fallback ATR in pips
        highs = df['high'].iloc[idx - period + 1:idx + 1]
        lows = df['low'].iloc[idx - period + 1:idx + 1]
        closes = df['close'].iloc[idx - period:idx]
        trs = np.maximum(highs.values - lows.values, np.abs(highs.values - closes.values), np.abs(lows.values - closes.values))
        atr_price_units = np.mean(trs)
        # Optional smoothing
        try:
            if ATR_SMOOTH:
                trs_series = pd.Series(trs)
                if ATR_SMOOTH_METHOD == 'ema':
                    atr_price_units = trs_series.ewm(span=ATR_SMOOTH_PERIOD, adjust=False).mean().iloc[-1]
                elif ATR_SMOOTH_METHOD == 'median':
                    period = min(len(trs), ATR_SMOOTH_PERIOD)
                    atr_price_units = trs_series.rolling(window=period, min_periods=1).median().iloc[-1]
                else:
                    atr_price_units = np.mean(trs)
        except Exception:
            atr_price_units = np.mean(trs)
        # Convert to pips using engine pip_size
        pip = self.get_pip_size()
        atr_pips = atr_price_units / pip
        return atr_pips

    def calculate_dynamic_risk(self, confidence, lot_size_factor=1.0, atr=None, balance=None):
        """Determine lot size and dynamic SL/TP for backtesting.

        Priority sizing method (mirrors trading engine):
        - Use RISK_PER_TRADE_PERCENT and pip value to compute lot size from risk amount and SL size.
        - Fallback to confidence-based sizing if any issues.
        """
        if atr is None:
            atr = FALLBACK_ATR_PIPS
        if balance is None:
            balance = self.balance

        def _clamp01(x):
            try:
                return max(0.0, min(1.0, float(x)))
            except Exception:
                return 0.0

        def _lerp(a, b, t):
            return float(a) + (float(b) - float(a)) * float(t)

        def _confidence_norm(conf):
            try:
                denom = max(1e-9, 1.0 - float(PREDICTION_THRESHOLD))
                return _clamp01((float(conf) - float(PREDICTION_THRESHOLD)) / denom)
            except Exception:
                return 0.0

        # Cap SL pips between configured STOP_LOSS_PIPS and MAX_SL_PIPS to avoid oversized SLs from ATR spikes
        # Gold hard floor - enforce minimum SL for XAUUSD volatility
        GOLD_MIN_SL_PIPS = 300
        base_sl_pips = float(min(max(atr, STOP_LOSS_PIPS), MAX_SL_PIPS))
        sl_pips = max(base_sl_pips, GOLD_MIN_SL_PIPS)  # Gold needs minimum 300 pips SL

        # Confidence-adaptive SL/TP shaping.
        tp_rr = 2.5
        if CONFIDENCE_ADAPTIVE_TP_SL:
            cn = _confidence_norm(confidence)
            sl_mult = _lerp(CONFIDENCE_SL_MIN_MULT, CONFIDENCE_SL_MAX_MULT, cn)
            tp_rr = _lerp(CONFIDENCE_TP_RR_MIN, CONFIDENCE_TP_RR_MAX, cn)
            sl_pips = sl_pips * sl_mult
            sl_pips = float(min(max(sl_pips, GOLD_MIN_SL_PIPS), MAX_SL_PIPS))
        tp_pips = sl_pips * tp_rr
        try:
            risk_amount = balance * RISK_PER_TRADE_PERCENT
            pip_value = self.get_pip_value()
            if sl_pips <= 0 or pip_value <= 0:
                raise ValueError("Invalid SL or pip value for sizing")
            raw_lots = risk_amount / (sl_pips * pip_value)
            lot_size = round(max(self.volume_min, min(self.volume_max, raw_lots * float(lot_size_factor))), 2)
        except Exception as e:
            logger.warning(f"Risk sizing fallback due to error: {e}")
            lot_size = max(self.volume_min, min(self.volume_max, round(confidence * float(lot_size_factor), 2)))
        return lot_size, sl_pips, tp_pips

    def _adjust_volume_for_actual_sl(self, volume, planned_sl_pips, actual_sl_pips):
        """Scale volume so effective risk matches planned risk after SL adjustments."""
        try:
            planned = float(planned_sl_pips)
            actual = float(actual_sl_pips)
            if planned <= 0 or actual <= 0:
                return volume
            adjusted = float(volume) * (planned / actual)
            if adjusted < self.volume_min:
                return None
            adjusted = max(self.volume_min, min(self.volume_max, adjusted))
            return round(adjusted, 2)
        except Exception:
            return volume

    def get_recent_atr_percentile(self, atr_series, idx, window=50, percentile=90):
        if idx < window:
            return None
        recent_atrs = np.array(atr_series[max(0, idx-window):idx])
        # Clip to avoid extreme outliers affecting percentile calculation
        recent_atrs_clipped = np.clip(recent_atrs, None, MAX_SL_PIPS)
        return np.percentile(recent_atrs_clipped, percentile)

    def _atr_pips_to_price(self, atr_pips):
        """Convert ATR from pips to price units for clear logs."""
        try:
            return float(atr_pips) * float(self.get_pip_size())
        except Exception:
            return float(atr_pips)

    def simulate_trade(self, signal, confidence, timestamp, price, volume=LOT_SIZE, df=None, idx=None, last_trade_was_loss=False, atr_series=None, lot_size_factor=1.0):
        """Simulate a trade execution with dynamic SL/TP and position sizing (confidence-based)."""
        try:
            # Calculate ATR for this bar
            atr = self.get_atr(df, idx) if df is not None and idx is not None else 10
            # Volatility filter: skip trade if ATR > 90th percentile of recent ATRs
            if atr_series is not None:
                atr_percentile = self.get_recent_atr_percentile(atr_series, idx)
                atr_clipped = min(atr, MAX_SL_PIPS)
                if atr_percentile is not None:
                    threshold = max(atr_percentile * VOLATILITY_FILTER_MULTIPLIER, STOP_LOSS_PIPS)
                    if atr_clipped > threshold:
                        logger.info(
                            "ATR %.2f pips (%.2f price units, clipped %.2f pips) exceeds volatility threshold %.2f pips "
                            "(90th percentile=%.2f pips), skipping trade.",
                            atr,
                            self._atr_pips_to_price(atr),
                            atr_clipped,
                            threshold,
                            atr_percentile
                        )
                        return None
            # Calculate position size based on ATR, risk, and confidence
            # After a loss, reduce position size by 50%
            if last_trade_was_loss:
                lot_size_factor *= 0.5
            lot_size, sl_pips, _ = self.calculate_dynamic_risk(confidence, lot_size_factor=lot_size_factor, atr=atr, balance=self.balance)
            position_size = lot_size
            # Calculate stop loss and take profit (TP = 2.5x SL)
            tp_pips = sl_pips * 2.5
            # sl_pips and tp_pips are in pips; convert to price units
            # Use swing-based SL to avoid same-candle SL hits
            pip = self.get_pip_size()
            if signal == 1:
                swing_low = self.get_recent_swing(df, idx, 'BUY') if df is not None and idx is not None else None
                atr_sl = price - (sl_pips * pip)
                if swing_low is not None:
                    sl = min(atr_sl, swing_low - (CANDLE_BUFFER_PIPS * pip))
                else:
                    sl = atr_sl
                tp = price + (tp_pips * pip)
                position_type = "BUY"
            else:  # SELL
                swing_high = self.get_recent_swing(df, idx, 'SELL') if df is not None and idx is not None else None
                atr_sl = price + (sl_pips * pip)
                if swing_high is not None:
                    sl = max(atr_sl, swing_high + (CANDLE_BUFFER_PIPS * pip))
                else:
                    sl = atr_sl
                tp = price - (tp_pips * pip)
                position_type = "SELL"
            # If structural SL is wider than planned SL, resize to keep risk per trade consistent.
            actual_sl_pips = abs(price - sl) / pip
            adjusted_volume = self._adjust_volume_for_actual_sl(position_size, sl_pips, actual_sl_pips)
            if adjusted_volume is None:
                logger.info(
                    f"Skipping {position_type}: actual SL {actual_sl_pips:.2f} pips requires volume below minimum."
                )
                return None
            position_size = adjusted_volume

            # Create position
            position = {
                'id': len(self.positions) + 1,
                'type': position_type,
                'volume': position_size,
                'open_price': price,
                'sl': sl,
                'tp': tp,
                'open_time': timestamp,
                'confidence': confidence,
                'trailing_sl': sl,  # Initial trailing stop loss
                'highest_price': price if position_type == "BUY" else None,
                'lowest_price': price if position_type == "SELL" else None,
                'atr': atr
            }
            self.positions.append(position)
            logger.info(f"Opened {position_type} position: {position}")
            return position
        except Exception as e:
            logger.error(f"Error simulating trade: {e}")
            return None
    
    def close_position(self, position, close_price, close_time, close_reason="TP/SL"):
        """Close a position and calculate P&L"""
        try:
            # Calculate P&L
            # Convert price difference to pips (price unit * 100 = pips for XAUUSD)
            # Then multiply by USD per pip per 1 lot (PIP_VALUE) and by number of lots
            if position['type'] == "BUY":
                pips_moved = (close_price - position['open_price']) / self.pip_size
                pnl = pips_moved * position['volume'] * self.pip_value
            else:  # SELL
                pips_moved = (position['open_price'] - close_price) / self.pip_size
                pnl = pips_moved * position['volume'] * self.pip_value
            
            # Update balance and equity
            self.balance += pnl
            self.equity = self.balance
            
            # Create trade record
            trade = {
                'position_id': position['id'],
                'type': position['type'],
                'volume': position['volume'],
                'open_price': position['open_price'],
                'close_price': close_price,
                'open_time': position['open_time'],
                'close_time': close_time,
                'pnl': pnl,
                'close_reason': close_reason,
                'confidence': position['confidence']
            }
            
            self.trades.append(trade)
            
            # Remove from open positions
            self.positions = [p for p in self.positions if p['id'] != position['id']]
            
            logger.info(f"Closed position {position['id']}: P&L = {pnl:.2f}")
            
            return trade
            
        except Exception as e:
            logger.error(f"Error closing position: {e}")
            return None
    
    def check_position_exits(self, current_price, current_time, df=None, idx=None):
        """Check if any positions should be closed using the same trailing rules as live."""
        closed_positions = []
        pip = self.get_pip_size()
        for position in self.positions[:]:
            close_reason = None
            close_price = None
            # Update trailing stop loss
            if position['type'] == "BUY":
                if position['highest_price'] is None or current_price > position['highest_price']:
                    position['highest_price'] = current_price
                # profit expressed in pips
                profit_pips = (current_price - position['open_price']) / pip
                trailing_start = max(float(TRAILING_START_PIPS), 1.0)
                trailing_stop = max(float(TRAILING_STOP_PIPS), 1.0)
                if profit_pips >= trailing_start:
                    new_trailing_sl = current_price - (trailing_stop * pip)
                    # Prevent trailing SL from crossing entry too early
                    if new_trailing_sl <= position['open_price']:
                        pass
                    elif new_trailing_sl > position['trailing_sl']:
                        position['trailing_sl'] = new_trailing_sl
                if current_price <= position['trailing_sl']:
                    close_reason = "TSL"
                    close_price = position['trailing_sl']
                elif current_price <= position['sl']:
                    close_reason = "SL"
                    close_price = position['sl']
                elif current_price >= position['tp']:
                    close_reason = "TP"
                    close_price = position['tp']
            else:  # SELL
                if position['lowest_price'] is None or current_price < position['lowest_price']:
                    position['lowest_price'] = current_price
                # profit expressed in pips
                profit_pips = (position['open_price'] - current_price) / pip
                trailing_start = max(float(TRAILING_START_PIPS), 1.0)
                trailing_stop = max(float(TRAILING_STOP_PIPS), 1.0)
                if profit_pips >= trailing_start:
                    new_trailing_sl = current_price + (trailing_stop * pip)
                    # Prevent trailing SL from crossing entry too early
                    if new_trailing_sl >= position['open_price']:
                        pass
                    elif new_trailing_sl < position['trailing_sl']:
                        position['trailing_sl'] = new_trailing_sl
                if current_price >= position['trailing_sl']:
                    close_reason = "TSL"
                    close_price = position['trailing_sl']
                elif current_price >= position['sl']:
                    close_reason = "SL"
                    close_price = position['sl']
                elif current_price <= position['tp']:
                    close_reason = "TP"
                    close_price = position['tp']
            if close_reason:
                trade = self.close_position(position, close_price, current_time, close_reason)
                if trade:
                    closed_positions.append(trade)
        return closed_positions
    
    def get_drawdown(self):
        """Return current drawdown as a fraction of peak equity."""
        if not hasattr(self, 'peak_equity'):
            self.peak_equity = self.initial_balance
        self.peak_equity = max(self.peak_equity, self.equity)
        return (self.peak_equity - self.equity) / self.peak_equity

    def run_backtest(self, df, model=None, use_ml_predictions=True):
        """Run backtest on historical data with dynamic SL/TP and position sizing."""
        logger.info("Starting backtest...")
        self.sync_symbol_params_from_mt5()
        logger.info(f"Backtest symbol params: pip_size={self.pip_size}, pip_value={self.pip_value}")
        self.reset_backtest()
        self.peak_equity = self.initial_balance
        # Precompute ATR series for volatility filter using engine get_atr (returns pips)
        if 'high' in df.columns and 'low' in df.columns and 'close' in df.columns:
            atr_list = [self.get_atr(df, i) for i in range(len(df))]
            atr_series = pd.Series(atr_list, index=df.index)
        else:
            atr_series = pd.Series([FALLBACK_ATR_PIPS]*len(df), index=df.index)
        if use_ml_predictions and model is not None:
            probabilities, predictions = model.predict(df)
            df['prediction'] = predictions
            df['probability'] = probabilities
            df['confidence'] = np.abs(probabilities - 0.5) * 2
        else:
            df['prediction'] = (df['rsi'] < 30).astype(int) - (df['rsi'] > 70).astype(int)
            df['confidence'] = 0.5
        last_signal = 0
        signal_threshold = PREDICTION_THRESHOLD
        buy_signals = 0
        sell_signals = 0
        hold_signals = 0
        trades_executed = 0
        signal_debug_log = []
        last_trade_was_loss = False
        for i, (timestamp, row) in enumerate(df.iterrows()):
            try:
                current_price = row['close']
                current_time = timestamp
                self.check_position_exits(current_price, current_time, df, i)
                # Dynamic drawdown-based tuning
                drawdown = self.get_drawdown()
                lot_size_factor = 1.0
                if drawdown > 0.07:
                    lot_size_factor = 0.5
                if use_ml_predictions and model is not None:
                    if row['prediction'] == 1 and row['confidence'] > signal_threshold:
                        signal = 1
                        buy_signals += 1
                    elif row['prediction'] == 0 and row['confidence'] > signal_threshold:
                        signal = -1
                        sell_signals += 1
                    else:
                        signal = 0
                        hold_signals += 1
                else:
                    signal = row['prediction']
                    if signal == 1:
                        buy_signals += 1
                    elif signal == -1:
                        sell_signals += 1
                    else:
                        hold_signals += 1
                signal_debug_log.append({
                    'timestamp': str(timestamp),
                    'prediction': row['prediction'],
                    'confidence': row['confidence'],
                    'signal': signal
                })
                if signal != 0 and signal != last_signal:
                    opposite_positions = [p for p in self.positions if 
                                        (signal == 1 and p['type'] == "SELL") or
                                        (signal == -1 and p['type'] == "BUY")]
                    for pos in opposite_positions:
                        self.close_position(pos, current_price, current_time, "Signal Change")
                    if signal == 1:
                        trade = self.simulate_trade(1, row['confidence'], current_time, current_price, df=df, idx=i, last_trade_was_loss=last_trade_was_loss, atr_series=atr_series, lot_size_factor=lot_size_factor)
                        if trade is not None:
                            trades_executed += 1
                    elif signal == -1:
                        trade = self.simulate_trade(-1, row['confidence'], current_time, current_price, df=df, idx=i, last_trade_was_loss=last_trade_was_loss, atr_series=atr_series, lot_size_factor=lot_size_factor)
                        if trade is not None:
                            trades_executed += 1
                    last_signal = signal
                    # Track if last trade was a loss
                    if len(self.trades) > 0:
                        last_trade_was_loss = self.trades[-1]['pnl'] < 0
                unrealized_pnl = 0
                pip = self.get_pip_size()
                pip_value = self.get_pip_value()
                for position in self.positions:
                    if position['type'] == "BUY":
                        pips_moved = (current_price - position['open_price']) / pip
                        unrealized_pnl += pips_moved * position['volume'] * pip_value
                    else:
                        pips_moved = (position['open_price'] - current_price) / pip
                        unrealized_pnl += pips_moved * position['volume'] * pip_value
                self.equity = self.balance + unrealized_pnl
            except Exception as e:
                logger.error(f"Error in backtest iteration {i}: {e}")
                continue
        final_price = df.iloc[-1]['close']
        final_time = df.index[-1]
        for position in self.positions[:]:
            self.close_position(position, final_price, final_time, "End of Backtest")
        self.calculate_performance_metrics(df)

        # Optional ATR diagnostics and plots
        try:
            if DIAGNOSTIC_PLOTS:
                import matplotlib.pyplot as plt
                ts = atr_series
                plt.figure(figsize=(10,4))
                plt.plot(ts.index, ts.values, label='ATR (pips)')
                plt.title('ATR time series')
                plt.xlabel('Time')
                plt.ylabel('ATR (pips)')
                plt.legend()
                plt.tight_layout()
                plt.savefig('backtest_atr_timeseries.png')
                plt.close()

                plt.figure(figsize=(6,4))
                plt.hist(ts.values, bins=40)
                plt.title('ATR distribution (pips)')
                plt.xlabel('ATR (pips)')
                plt.ylabel('Count')
                plt.tight_layout()
                plt.savefig('backtest_atr_hist.png')
                plt.close()
                logger.info('Saved ATR diagnostic plots: backtest_atr_timeseries.png, backtest_atr_hist.png')
        except Exception as e:
            logger.warning(f"Failed to generate ATR diagnostic plots: {e}")

        print(f"\nDEBUG SIGNAL STATS:")
        print(f"Buy signals: {buy_signals}")
        print(f"Sell signals: {sell_signals}")
        print(f"Hold signals: {hold_signals}")
        print(f"Trades executed: {trades_executed}")
        print(f"First 10 signals: {signal_debug_log[:10]}")
        print(f"Last 10 signals: {signal_debug_log[-10:]}")
        logger.info("Backtest completed")
        return self.performance_metrics

    def replay_backtest(self, df, model=None, use_ml_predictions=True, delay_seconds=0.0, max_steps=None, log_every=1):
        """Replay historical candles step-by-step like live trading.

        Args:
            df: Feature-engineered dataframe.
            model: Trained model instance (ensemble or single model).
            use_ml_predictions: If True, use model predictions. Otherwise use RSI fallback.
            delay_seconds: Sleep duration between candles to simulate real-time.
            max_steps: Optional max number of candles to replay.
            log_every: Log replay progress every N candles.
        """
        logger.info(
            "Starting replay backtest (delay=%.3fs, max_steps=%s, log_every=%s)...",
            float(delay_seconds),
            str(max_steps),
            str(log_every)
        )
        self.sync_symbol_params_from_mt5()
        logger.info(f"Replay symbol params: pip_size={self.pip_size}, pip_value={self.pip_value}")
        self.reset_backtest()
        self.peak_equity = self.initial_balance

        replay_df = df.copy()
        if max_steps is not None:
            try:
                m = int(max_steps)
                if m > 0:
                    replay_df = replay_df.iloc[:m].copy()
            except Exception:
                pass
        if replay_df.empty:
            logger.warning("Replay dataframe is empty")
            return {}

        # Precompute ATR series for volatility filter.
        if 'high' in replay_df.columns and 'low' in replay_df.columns and 'close' in replay_df.columns:
            atr_list = [self.get_atr(replay_df, i) for i in range(len(replay_df))]
            atr_series = pd.Series(atr_list, index=replay_df.index)
        else:
            atr_series = pd.Series([FALLBACK_ATR_PIPS] * len(replay_df), index=replay_df.index)

        if use_ml_predictions and model is not None:
            probabilities, predictions = model.predict(replay_df)
            replay_df['prediction'] = predictions
            replay_df['probability'] = probabilities
            replay_df['confidence'] = np.abs(probabilities - 0.5) * 2
        else:
            replay_df['prediction'] = (replay_df['rsi'] < 30).astype(int) - (replay_df['rsi'] > 70).astype(int)
            replay_df['confidence'] = 0.5

        total_steps = len(replay_df)
        log_every = max(1, int(log_every) if log_every is not None else 1)

        last_signal = 0
        signal_threshold = PREDICTION_THRESHOLD
        buy_signals = 0
        sell_signals = 0
        hold_signals = 0
        trades_executed = 0
        last_trade_was_loss = False

        for i, (timestamp, row) in enumerate(replay_df.iterrows(), start=1):
            try:
                current_price = row['close']
                current_time = timestamp
                self.check_position_exits(current_price, current_time, replay_df, i - 1)

                # Dynamic drawdown-based tuning
                drawdown = self.get_drawdown()
                lot_size_factor = 1.0
                if drawdown > 0.07:
                    lot_size_factor = 0.5

                if use_ml_predictions and model is not None:
                    if row['prediction'] == 1 and row['confidence'] > signal_threshold:
                        signal = 1
                        buy_signals += 1
                    elif row['prediction'] == 0 and row['confidence'] > signal_threshold:
                        signal = -1
                        sell_signals += 1
                    else:
                        signal = 0
                        hold_signals += 1
                else:
                    signal = row['prediction']
                    if signal == 1:
                        buy_signals += 1
                    elif signal == -1:
                        sell_signals += 1
                    else:
                        hold_signals += 1

                if signal != 0 and signal != last_signal:
                    opposite_positions = [
                        p for p in self.positions
                        if (signal == 1 and p['type'] == "SELL") or (signal == -1 and p['type'] == "BUY")
                    ]
                    for pos in opposite_positions:
                        self.close_position(pos, current_price, current_time, "Signal Change")

                    if signal == 1:
                        trade = self.simulate_trade(
                            1, row['confidence'], current_time, current_price,
                            df=replay_df, idx=i - 1, last_trade_was_loss=last_trade_was_loss,
                            atr_series=atr_series, lot_size_factor=lot_size_factor
                        )
                        if trade is not None:
                            trades_executed += 1
                    elif signal == -1:
                        trade = self.simulate_trade(
                            -1, row['confidence'], current_time, current_price,
                            df=replay_df, idx=i - 1, last_trade_was_loss=last_trade_was_loss,
                            atr_series=atr_series, lot_size_factor=lot_size_factor
                        )
                        if trade is not None:
                            trades_executed += 1

                    last_signal = signal
                    if len(self.trades) > 0:
                        last_trade_was_loss = self.trades[-1]['pnl'] < 0

                # Mark-to-market equity.
                unrealized_pnl = 0.0
                pip = self.get_pip_size()
                pip_value = self.get_pip_value()
                for position in self.positions:
                    if position['type'] == "BUY":
                        pips_moved = (current_price - position['open_price']) / pip
                        unrealized_pnl += pips_moved * position['volume'] * pip_value
                    else:
                        pips_moved = (position['open_price'] - current_price) / pip
                        unrealized_pnl += pips_moved * position['volume'] * pip_value
                self.equity = self.balance + unrealized_pnl

                if i == 1 or i == total_steps or (i % log_every == 0):
                    logger.info(
                        "[Replay %d/%d] t=%s close=%.2f pred=%s conf=%.4f open_pos=%d balance=%.2f equity=%.2f",
                        i, total_steps, str(current_time), float(current_price),
                        str(row['prediction']), float(row['confidence']),
                        len(self.positions), float(self.balance), float(self.equity)
                    )

                if delay_seconds and delay_seconds > 0:
                    time.sleep(float(delay_seconds))

            except Exception as e:
                logger.error(f"Error in replay iteration {i}: {e}")
                continue

        # Close remaining positions at final candle close.
        final_price = replay_df.iloc[-1]['close']
        final_time = replay_df.index[-1]
        for position in self.positions[:]:
            self.close_position(position, final_price, final_time, "End of Replay")

        self.calculate_performance_metrics(replay_df)

        logger.info(
            "Replay completed. buy_signals=%d sell_signals=%d hold_signals=%d trades=%d final_balance=%.2f",
            buy_signals, sell_signals, hold_signals, trades_executed, float(self.balance)
        )
        return self.performance_metrics
    
    def calculate_performance_metrics(self, df):
        """Calculate comprehensive performance metrics"""
        try:
            if not self.trades:
                logger.warning("No trades executed in backtest")
                return
            
            # Convert trades to DataFrame
            trades_df = pd.DataFrame(self.trades)
            
            # Basic metrics
            total_trades = len(trades_df)
            winning_trades = len(trades_df[trades_df['pnl'] > 0])
            losing_trades = len(trades_df[trades_df['pnl'] < 0])
            
            win_rate = winning_trades / total_trades if total_trades > 0 else 0
            
            # P&L metrics
            total_pnl = trades_df['pnl'].sum()
            gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
            gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
            
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
            
            # Average trade metrics
            avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
            avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0
            avg_loss_abs = abs(avg_loss)
            
            # Risk metrics
            max_drawdown = self.calculate_max_drawdown()
            sharpe_ratio = self.calculate_sharpe_ratio()
            
            # Return metrics
            total_return = (self.balance - self.initial_balance) / self.initial_balance
            annualized_return = self.calculate_annualized_return(df)
            
            # Store metrics
            self.performance_metrics = {
                'total_trades': total_trades,
                'winning_trades': winning_trades,
                'losing_trades': losing_trades,
                'win_rate': win_rate,
                'total_pnl': total_pnl,
                'gross_profit': gross_profit,
                'gross_loss': gross_loss,
                'profit_factor': profit_factor,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'avg_loss_abs': avg_loss_abs,
                'max_drawdown': max_drawdown,
                'sharpe_ratio': sharpe_ratio,
                'total_return': total_return,
                'annualized_return': annualized_return,
                'final_balance': self.balance,
                'initial_balance': self.initial_balance
            }
            
            # Log results
            logger.info("=== BACKTEST RESULTS ===")
            logger.info(f"Total Trades: {total_trades}")
            logger.info(f"Win Rate: {win_rate:.2%}")
            logger.info(f"Total P&L: ${total_pnl:.2f}")
            logger.info(f"Profit Factor: {profit_factor:.2f}")
            logger.info(f"Max Drawdown: {max_drawdown:.2%}")
            logger.info(f"Sharpe Ratio: {sharpe_ratio:.2f}")
            logger.info(f"Total Return: {total_return:.2%}")
            logger.info(f"Final Balance: ${self.balance:.2f}")
            
        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
    
    def calculate_max_drawdown(self):
        """Calculate maximum drawdown"""
        try:
            if not self.trades:
                return 0
            
            # Create equity curve
            trades_df = pd.DataFrame(self.trades)
            trades_df = trades_df.sort_values('close_time')
            
            equity_curve = [self.initial_balance]
            peak = self.initial_balance
            max_dd = 0
            
            for _, trade in trades_df.iterrows():
                equity_curve.append(equity_curve[-1] + trade['pnl'])
                current_equity = equity_curve[-1]
                
                if current_equity > peak:
                    peak = current_equity
                
                drawdown = (peak - current_equity) / peak
                max_dd = max(max_dd, drawdown)
            
            return max_dd
            
        except Exception as e:
            logger.error(f"Error calculating max drawdown: {e}")
            return 0
    
    def calculate_sharpe_ratio(self, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        try:
            if not self.trades:
                return 0
            
            trades_df = pd.DataFrame(self.trades)
            returns = trades_df['pnl'] / self.initial_balance
            
            if len(returns) < 2:
                return 0
            
            avg_return = returns.mean()
            std_return = returns.std()
            
            if std_return == 0:
                return 0
            
            sharpe = (avg_return - risk_free_rate) / std_return
            return sharpe
            
        except Exception as e:
            logger.error(f"Error calculating Sharpe ratio: {e}")
            return 0
    
    def calculate_annualized_return(self, df):
        """Calculate annualized return"""
        try:
            if not self.trades:
                return 0
            
            # Calculate time period
            start_date = df.index[0]
            end_date = df.index[-1]
            days = (end_date - start_date).days
            
            if days == 0:
                return 0
            
            total_return = (self.balance - self.initial_balance) / self.initial_balance
            annualized_return = ((1 + total_return) ** (365 / days)) - 1
            
            return annualized_return
            
        except Exception as e:
            logger.error(f"Error calculating annualized return: {e}")
            return 0
    
    def plot_results(self, save_path=None):
        """Plot backtest results"""
        try:
            if not self.trades:
                logger.warning("No trades to plot")
                return
            
            trades_df = pd.DataFrame(self.trades)
            trades_df = trades_df.sort_values('close_time')
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('XAUUSD AI Trading Bot - Backtest Results', fontsize=16)
            
            # 1. Equity Curve
            equity_curve = [self.initial_balance]
            for _, trade in trades_df.iterrows():
                equity_curve.append(equity_curve[-1] + trade['pnl'])
            
            axes[0, 0].plot(equity_curve, label='Equity Curve', linewidth=2)
            axes[0, 0].axhline(y=self.initial_balance, color='r', linestyle='--', label='Initial Balance')
            axes[0, 0].set_title('Equity Curve')
            axes[0, 0].set_ylabel('Balance ($)')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            
            # 2. Trade P&L Distribution
            axes[0, 1].hist(trades_df['pnl'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 1].axvline(x=0, color='red', linestyle='--', label='Break-even')
            axes[0, 1].set_title('Trade P&L Distribution')
            axes[0, 1].set_xlabel('P&L ($)')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            
            # 3. Cumulative P&L
            cumulative_pnl = trades_df['pnl'].cumsum()
            axes[1, 0].plot(cumulative_pnl, label='Cumulative P&L', linewidth=2)
            axes[1, 0].set_title('Cumulative P&L')
            axes[1, 0].set_ylabel('P&L ($)')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
            
            # 4. Win/Loss Analysis
            win_loss_data = [len(trades_df[trades_df['pnl'] > 0]), len(trades_df[trades_df['pnl'] < 0])]
            labels = ['Winning Trades', 'Losing Trades']
            colors = ['green', 'red']
            
            axes[1, 1].pie(win_loss_data, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title('Win/Loss Distribution')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Backtest results saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting results: {e}")
    
    def generate_report(self, save_path=None):
        """Generate detailed backtest report"""
        try:
            if not self.performance_metrics:
                logger.warning("No performance metrics available")
                return
            
            report = f"""
XAUUSD AI Trading Bot - Backtest Report
=======================================

Test Period: {BACKTEST_START_DATE} to {BACKTEST_END_DATE}
Initial Balance: ${self.initial_balance:,.2f}
Final Balance: ${self.balance:,.2f}

TRADING STATISTICS:
------------------
Total Trades: {self.performance_metrics['total_trades']}
Winning Trades: {self.performance_metrics['winning_trades']}
Losing Trades: {self.performance_metrics['losing_trades']}
Win Rate: {self.performance_metrics['win_rate']:.2%}

P&L ANALYSIS:
-------------
Total P&L: ${self.performance_metrics['total_pnl']:,.2f}
Gross Profit: ${self.performance_metrics['gross_profit']:,.2f}
Gross Loss: ${self.performance_metrics['gross_loss']:,.2f}
Profit Factor: {self.performance_metrics['profit_factor']:.2f}

AVERAGE TRADE METRICS:
---------------------
Average Win: ${self.performance_metrics['avg_win']:.2f}
Average Loss: ${self.performance_metrics['avg_loss_abs']:.2f}

RISK METRICS:
-------------
Maximum Drawdown: {self.performance_metrics['max_drawdown']:.2%}
Sharpe Ratio: {self.performance_metrics['sharpe_ratio']:.2f}

RETURN METRICS:
--------------
Total Return: {self.performance_metrics['total_return']:.2%}
Annualized Return: {self.performance_metrics['annualized_return']:.2%}

CONFIGURATION:
--------------
Model Type: {MODEL_TYPE}
Sizing: Risk-per-trade = {RISK_PER_TRADE_PERCENT:.2%}, Pip Value = ${self.pip_value:.2f}, Lot Cap = {self.volume_max}
Stop Loss: {STOP_LOSS_PIPS} pips
Take Profit: {TAKE_PROFIT_PIPS} pips
Daily Risk Limit: {DAILY_RISK_LIMIT:.1%}
            """
            
            if save_path:
                with open(save_path, 'w') as f:
                    f.write(report)
                logger.info(f"Backtest report saved to {save_path}")
            
            print(report)
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")

# Global instance
backtest_engine = BacktestEngine() 
