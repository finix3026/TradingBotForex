"""
Main entry point for XAUUSD AI Trading Bot
"""

import os
import sys
import time
import logging
import argparse
from datetime import datetime, timedelta
import schedule
import pandas as pd

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import *
from data.data_fetcher import fetch_combined_historical_data, fetch_historical_data, fetch_recent_candles
from features.feature_engineer import feature_engineer
from models.ml_model import ml_model
from models.ensemble_model import ensemble_model
from execution.trading_engine import trading_engine
from backtesting.backtest_engine import backtest_engine

# Setup logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class XAUUSDTradingBot:
    def __init__(self):
        self.is_running = False
        self.last_prediction_time = None
        self.prediction_interval = 300  # 5 minutes

        # Rolling market buffer to avoid refetching full history repeatedly
        self.market_buffer = None  # pandas DataFrame of recent candles (append-only)
        self.last_processed_candle = None  # timestamp of the last closed candle processed
        self.disabled_for_day = False  # hard kill switch for the day
        
    def train_model(self):
        """Train the ML model on historical data (MT5 ONLY)"""
        try:
            logger.info("Starting model training...")
            
            # Fetch historical data from MT5 only
            logger.info(f"Fetching historical data from MT5...")
            df = fetch_combined_historical_data()
            
            if df is None or len(df) < 1000:
                logger.error("Insufficient historical data for training")
                return False
            
            # Engineer features
            logger.info("Engineering features...")
            df = feature_engineer.engineer_features(df)
            
            if len(df) < 500:
                logger.error("Insufficient data after feature engineering")
                return False
            
            # Train model based on configuration
            if MODEL_TYPE == "ensemble":
                logger.info("Training ensemble model...")
                results = ensemble_model.train_ensemble(df)
                if results:
                    ensemble_model.save_ensemble()
                    logger.info("Ensemble model training completed successfully")
                    return True
                else:
                    logger.error("Ensemble model training failed")
                    return False
            else:
                logger.info("Training single ML model...")
                results = ml_model.train_model(df)
                if results:
                    ml_model.save_model()
                    logger.info("Single model training completed successfully")
                    return True
                else:
                    logger.error("Single model training failed")
                    return False
                
        except Exception as e:
            logger.error(f"Error in model training: {e}")
            return False
    
    def run_backtest(self):
        """Run backtest on historical data (MT5 ONLY)"""
        try:
            logger.info("Starting backtest...")
            
            # Fetch historical data for backtest period from MT5 only
            from datetime import datetime
            start_date = datetime.strptime(BACKTEST_START_DATE, "%Y-%m-%d")
            end_date = datetime.strptime(BACKTEST_END_DATE, "%Y-%m-%d")
            df = fetch_historical_data(start_date=start_date, end_date=end_date)
            if df is None:
                logger.error("Failed to fetch historical data for backtest")
                return False
            
            # Engineer features
            df = feature_engineer.engineer_features(df)
            
            # Load trained model if available
            if MODEL_TYPE == "ensemble":
                model_loaded = ensemble_model.load_ensemble()
                if model_loaded:
                    logger.info("Running backtest with ensemble model...")
                    results = backtest_engine.run_backtest(df, ensemble_model, use_ml_predictions=True)
                else:
                    logger.info("Running backtest with simple strategy...")
                    results = backtest_engine.run_backtest(df, None, use_ml_predictions=False)
            else:
                model_loaded = ml_model.load_model()
                if model_loaded:
                    logger.info("Running backtest with single ML model...")
                    results = backtest_engine.run_backtest(df, ml_model, use_ml_predictions=True)
                else:
                    logger.info("Running backtest with simple strategy...")
                    results = backtest_engine.run_backtest(df, None, use_ml_predictions=False)
            
            if results:
                # Generate reports
                backtest_engine.plot_results("backtest_results.png")
                backtest_engine.generate_report("backtest_report.txt")
                logger.info("Backtest completed successfully")
                return True
            else:
                logger.error("Backtest failed")
                return False
                
        except Exception as e:
            logger.error(f"Error in backtest: {e}")
            return False

    def run_replay(self, replay_delay=0.0, replay_max_steps=None, replay_log_every=1, replay_days=None):
        """Replay historical data step-by-step to mimic live trading decisions."""
        try:
            logger.info(
                "Starting replay mode (delay=%.3fs, max_steps=%s, log_every=%s, days=%s)...",
                float(replay_delay), str(replay_max_steps), str(replay_log_every), str(replay_days)
            )

            # Fetch historical data for configured backtest period
            if replay_days is not None and int(replay_days) > 0:
                end_date = datetime.now()
                start_date = end_date - timedelta(days=int(replay_days))
            else:
                start_date = datetime.strptime(BACKTEST_START_DATE, "%Y-%m-%d")
                end_date = datetime.strptime(BACKTEST_END_DATE, "%Y-%m-%d")
            df = fetch_historical_data(start_date=start_date, end_date=end_date)
            if df is None:
                logger.error("Failed to fetch historical data for replay")
                return False

            # Engineer features once, then replay sequentially
            df = feature_engineer.engineer_features(df)
            if df is None or df.empty:
                logger.error("No data after feature engineering for replay")
                return False

            if MODEL_TYPE == "ensemble":
                model_loaded = ensemble_model.load_ensemble()
                if model_loaded:
                    logger.info("Running replay with ensemble model...")
                    results = backtest_engine.replay_backtest(
                        df, ensemble_model, use_ml_predictions=True,
                        delay_seconds=replay_delay, max_steps=replay_max_steps, log_every=replay_log_every
                    )
                else:
                    logger.info("Running replay with simple strategy...")
                    results = backtest_engine.replay_backtest(
                        df, None, use_ml_predictions=False,
                        delay_seconds=replay_delay, max_steps=replay_max_steps, log_every=replay_log_every
                    )
            else:
                model_loaded = ml_model.load_model()
                if model_loaded:
                    logger.info("Running replay with single ML model...")
                    results = backtest_engine.replay_backtest(
                        df, ml_model, use_ml_predictions=True,
                        delay_seconds=replay_delay, max_steps=replay_max_steps, log_every=replay_log_every
                    )
                else:
                    logger.info("Running replay with simple strategy...")
                    results = backtest_engine.replay_backtest(
                        df, None, use_ml_predictions=False,
                        delay_seconds=replay_delay, max_steps=replay_max_steps, log_every=replay_log_every
                    )

            if results:
                backtest_engine.generate_report("replay_backtest_report.txt")
                logger.info("Replay completed successfully")
                return True
            logger.error("Replay failed")
            return False

        except Exception as e:
            logger.error(f"Error in replay mode: {e}")
            return False
    
    def _timeframe_to_seconds(self, timeframe):
        mapping = {
            'M1': 60,
            'M5': 300,
            'M15': 900,
            'M30': 1800,
            'H1': 3600,
            'H4': 14400,
            'D1': 86400
        }
        return mapping.get(timeframe, 900)

    def refresh_market_buffer(self):
        """Efficiently refresh an append-only rolling buffer of recent candles."""
        try:
            # Fetch a limited number of recent candles and append only new rows
            new_df = fetch_recent_candles(count=500)
            if new_df is None or new_df.empty:
                logger.warning("No recent candles fetched to refresh buffer")
                return

            # Ensure index is DatetimeIndex
            new_df.index = pd.to_datetime(new_df.index)

            if self.market_buffer is None or self.market_buffer.empty:
                self.market_buffer = new_df.copy()
                logger.info(f"Market buffer initialized with {len(self.market_buffer)} candles")
                return

            # Append only rows with index > last known index
            last_idx = self.market_buffer.index[-1]
            additions = new_df.loc[new_df.index > last_idx]
            if additions is not None and len(additions) > 0:
                self.market_buffer = pd.concat([self.market_buffer, additions])
                # Trim buffer to LOOKBACK_PERIOD to avoid unbounded growth
                try:
                    self.market_buffer = self.market_buffer.iloc[-LOOKBACK_PERIOD:]
                except Exception:
                    pass
                logger.info(f"Appended {len(additions)} new candles to market buffer (total {len(self.market_buffer)})")
            else:
                logger.debug("No new candles to append to market buffer")

        except Exception as e:
            logger.error(f"Error refreshing market buffer: {e}")

    def get_trading_signal(self):
        """Get current trading signal from ML model. Returns (prediction:int or None, confidence:float or None, prob_raw:float or None)"""
        try:
            # Ensure buffer is available
            if self.market_buffer is None or len(self.market_buffer) < 50:
                logger.warning("Insufficient market buffer for prediction")
                return None, None, None

            df = self.market_buffer.copy()

            # Engineer features
            df = feature_engineer.engineer_features(df)
            if df is None or len(df) == 0:
                logger.warning("No data after feature engineering")
                return None, None, None

            latest_data = df.iloc[-1:]

            # Make prediction and return raw probability for margin checks
            if MODEL_TYPE == "ensemble" and ensemble_model.is_trained:
                probabilities, predictions = ensemble_model.predict(latest_data)
                prob_raw = float(probabilities[0]) if probabilities is not None else None
                confidence = float(ensemble_model.get_prediction_confidence(probabilities)[0]) if probabilities is not None else None
                prediction = int(predictions[0])
                return prediction, confidence, prob_raw

            elif ml_model.is_trained:
                probabilities, predictions = ml_model.predict(latest_data)
                if probabilities is not None and predictions is not None:
                    prob_raw = float(probabilities[0])
                    confidence = float(ml_model.get_prediction_confidence(probabilities)[0])
                    prediction = int(predictions[0])
                    return prediction, confidence, prob_raw
                else:
                    return None, None, None

            else:
                logger.warning("Model not trained, using RSI fallback strategy")
                rsi = latest_data.get('rsi')
                if rsi is None:
                    logger.warning("RSI not available in fallback, skipping")
                    return None, None, None
                rsi_val = float(rsi.iloc[0])
                if rsi_val < 30:
                    return 1, 0.6, 0.6  # BUY signal with fallback confidence
                elif rsi_val > 70:
                    return 0, 0.6, 0.6  # SELL signal with fallback confidence
                else:
                    return None, 0.0, 0.0

        except Exception as e:
            logger.error(f"Error getting trading signal: {e}")
            return None, None, None
    
    def get_trend_direction(self):
        """Return trend direction using MA50 with a neutral buffer.

        Prefer using the append-only `market_buffer` to avoid refetching full history.
        """
        # Ensure market buffer is populated and sufficiently long
        if self.market_buffer is None or len(self.market_buffer) < 60:
            self.refresh_market_buffer()
        df = self.market_buffer
        if df is None or len(df) < 50 or 'close' not in df.columns:
            logger.warning(f"Insufficient market buffer for trend direction. Columns: {df.columns if df is not None else 'None'}")
            return None
        close = df['close']
        ma50 = close.rolling(50).mean().iloc[-1]
        last_close = close.iloc[-1]
        neutral_band_price = TREND_FILTER_NEUTRAL_BAND_PIPS * PIP_SIZE
        if last_close > (ma50 + neutral_band_price):
            return 'bullish'
        elif last_close < (ma50 - neutral_band_price):
            return 'bearish'
        else:
            return None
    
    def check_market_status(self):
        """Check and log current market status"""
        try:
            is_open = trading_engine.is_market_open()
            if is_open:
                logger.info("Market status: OPEN - Ready for trading")
            else:
                logger.info("Market status: CLOSED - Waiting for market to open")
            return is_open
        except Exception as e:
            logger.error(f"Error checking market status: {e}")
            return False
    
    def execute_trading_logic(self):
        """Execute trading logic based on ML predictions with market status and safety checks.
        Implements:
        - market buffer refresh (no full refetches)
        - candle-close synchronization (only act on closed M15 candle)
        - probability-margin check (avoid weak 51/49 signals)
        - daily loss and trade count enforcement
        """
        try:
            logger.info("=== Starting trading logic execution ===")

            # Respect hard daily kill switch
            if self.disabled_for_day:
                logger.warning("Trading disabled for the rest of the day due to previous loss limit violation")
                return

            # Basic connectivity check
            market_open = trading_engine.force_market_open_check()
            logger.info(f"Market status check: {'OPEN' if market_open else 'CLOSED'}")
            if not market_open:
                logger.info("Market is closed - skipping trading logic")
                return

            # Refresh small rolling buffer (append-only) - avoids refetching whole history
            self.refresh_market_buffer()
            if self.market_buffer is None or len(self.market_buffer) < 50:
                logger.warning("Insufficient market buffer for trading")
                return

            # Enforce candle-close synchronization: act only on new closed candle for configured timeframe
            latest_candle_time = self.market_buffer.index[-1]
            timeframe_seconds = self._timeframe_to_seconds(TIMEFRAME)
            latest_candle_close = latest_candle_time + timedelta(seconds=timeframe_seconds)
            now = datetime.now()
            # Wait until candle is closed (small safety margin)
            if now < (latest_candle_close - timedelta(seconds=2)):
                logger.info("Latest candle still open - skipping until it closes to avoid unstable predictions")
                return
            # Avoid first minutes after new candle opens (reduce wick/spread noise)
            if CANDLE_OPEN_COOLDOWN_SECONDS and now < (latest_candle_close + timedelta(seconds=CANDLE_OPEN_COOLDOWN_SECONDS)):
                logger.info(f"New candle just opened - waiting {CANDLE_OPEN_COOLDOWN_SECONDS}s before trading")
                return

            # Skip if we've already processed this closed candle
            if self.last_processed_candle is not None and latest_candle_time <= self.last_processed_candle:
                logger.debug("No new closed candle since last processing - skipping")
                return

            # Rate limit predictions within prediction_interval to avoid spamming
            if (self.last_prediction_time and (now - self.last_prediction_time).seconds < self.prediction_interval):
                logger.info(f"Too soon for new prediction. Last: {self.last_prediction_time}, Current: {now}")
                return

            # Safety: check daily loss limit and disable trading for the day if exceeded
            account_info = trading_engine.get_account_info()
            if account_info is not None:
                max_loss_allowed = account_info['balance'] * MAX_DAILY_LOSS_PERCENT
                # Use current daily_pnl if available (tests or other code may set it), otherwise refresh
                current_daily_pnl = trading_engine.daily_pnl
                if abs(current_daily_pnl) < 1e-6:
                    try:
                        trading_engine.update_daily_pnl()
                    except Exception:
                        pass
                    current_daily_pnl = trading_engine.daily_pnl
                if current_daily_pnl <= -max_loss_allowed:
                    logger.warning(f"Daily loss threshold hit (${current_daily_pnl:.2f} <= -${max_loss_allowed:.2f}). Disabling trading for the day.")
                    self.disabled_for_day = True
                    return

            # Safety: cap number of daily trades
            if trading_engine.daily_trades >= MAX_DAILY_TRADES:
                logger.warning(f"Max daily trades reached ({trading_engine.daily_trades} >= {MAX_DAILY_TRADES}) - skipping until tomorrow")
                return

            logger.info("Getting trading signal...")
            signal, confidence, prob_raw = self.get_trading_signal()
            if signal is None:
                logger.info("No trading signal generated")
                # Mark candle as processed even if no signal to avoid re-processing the same candle
                self.last_processed_candle = latest_candle_time
                return

            logger.info(f"Signal generated: {signal} (1=BUY, 0=SELL), Confidence: {confidence}, RawProb: {prob_raw}")

            # Check if we should trade based on confidence
            if confidence is None or confidence < PREDICTION_THRESHOLD:
                logger.info(f"Confidence too low or not available: {confidence} < {PREDICTION_THRESHOLD}")
                self.last_processed_candle = latest_candle_time
                return

            # Require probability separation (avoid 51/49 style outputs)
            if prob_raw is not None:
                prob_margin_raw = abs(2.0 * prob_raw - 1.0)  # equivalent to abs(prob_buy - prob_sell)
                if prob_margin_raw < PROB_MARGIN:
                    logger.info(f"Probability margin too small: {prob_margin_raw:.4f} < {PROB_MARGIN} - skipping trade")
                    self.last_processed_candle = latest_candle_time
                    return

            # Trend filter: skip BUY during bearish trend and skip SELL during bullish trend.
            # Optional relaxation: allow strong counter-trend setups.
            trend = self.get_trend_direction()
            counter_trend = (signal == 1 and trend == 'bearish') or (signal == 0 and trend == 'bullish')
            if counter_trend:
                allow_counter = bool(ALLOW_COUNTER_TREND_ON_HIGH_CONFIDENCE) and (confidence is not None) and (confidence >= COUNTER_TREND_CONFIDENCE_THRESHOLD)
                if allow_counter:
                    logger.info(
                        f"Trend filter override: counter-trend trade allowed (confidence={confidence:.4f} >= {COUNTER_TREND_CONFIDENCE_THRESHOLD})."
                    )
                else:
                    if signal == 1:
                        logger.info("Trend filter: Bearish trend, skipping BUY trade.")
                    else:
                        logger.info("Trend filter: Bullish trend, skipping SELL trade.")
                    self.last_processed_candle = latest_candle_time
                    return
            logger.info(f"Confidence and margin checks passed: confidence={confidence:.4f}, margin={prob_margin_raw:.4f}")

            # Get current positions
            open_positions = trading_engine.get_open_positions()
            logger.info(f"Current open positions: {len(open_positions)}")

            # Track if last trade was a loss
            trade_history = trading_engine.get_trade_history()
            last_trade_was_loss = False
            if trade_history and len(trade_history) > 0:
                last_trade = trade_history[-1]
                last_trade_was_loss = last_trade.get('pnl', 0) < 0

            # If using fallback (model not trained), reduce lot size
            fallback_lot_factor = None
            if not (MODEL_TYPE == 'ensemble' and ensemble_model.is_trained) and not ml_model.is_trained:
                logger.info("Using RSI fallback strategy - reducing lot size for safety")
                fallback_lot_factor = FALLBACK_LOT_FACTOR

            # Execute trades based on signal
            if signal == 1:  # BUY signal
                buy_positions = [p for p in open_positions if p.type == 0]  # 0 = BUY
                if not buy_positions:
                    logger.info(f"Opening BUY position with confidence {confidence:.2f}")
                    result = trading_engine.open_buy_position(confidence, "ML_BUY", last_trade_was_loss=last_trade_was_loss, lot_size_factor_override=fallback_lot_factor)
                    if result:
                        logger.info("BUY position opened successfully")
                    else:
                        logger.error("Failed to open BUY position")
                else:
                    logger.info("BUY position already exists")
            elif signal == 0:  # SELL signal
                sell_positions = [p for p in open_positions if p.type == 1]  # 1 = SELL
                if not sell_positions:
                    logger.info(f"Opening SELL position with confidence {confidence:.2f}")
                    result = trading_engine.open_sell_position(confidence, "ML_SELL", last_trade_was_loss=last_trade_was_loss, lot_size_factor_override=fallback_lot_factor)
                    if result:
                        logger.info("SELL position opened successfully")
                    else:
                        logger.error("Failed to open SELL position")
                else:
                    logger.info("SELL position already exists")

            # Mark candle as processed and update last prediction time
            self.last_processed_candle = latest_candle_time
            self.last_prediction_time = now
            logger.info(f"Updated last prediction time: {self.last_prediction_time}, last processed candle: {self.last_processed_candle}")

            # Update daily P&L
            trading_engine.update_daily_pnl()
            logger.info("=== Trading logic execution completed ===")

        except Exception as e:
            logger.error(f"Error in trading logic: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
    
    def start_live_trading(self):
        """Start live trading with market status monitoring"""
        try:
            logger.info("Starting live trading...")
            
            # Check connection
            if not trading_engine.connected:
                logger.error("Trading engine not connected")
                return False
            
            # Load model if available
            if MODEL_TYPE == "ensemble":
                if not ensemble_model.load_ensemble():
                    logger.warning("No trained ensemble model found, using simple strategy")
            else:
                if not ml_model.load_model():
                    logger.warning("No trained model found, using simple strategy")
            
            # Set up scheduling
            schedule.every(15).seconds.do(self.execute_trading_logic)
            schedule.every(5).seconds.do(trading_engine.update_trailing_stops)
            schedule.every(1).minutes.do(self.check_market_status)  # Check market status every minute
            
            self.is_running = True
            logger.info("Live trading started with market monitoring. Press Ctrl+C to stop.")
            
            # Main trading loop
            while self.is_running:
                try:
                    schedule.run_pending()
                    time.sleep(1)
                except KeyboardInterrupt:
                    logger.info("Stopping live trading...")
                    self.stop_live_trading()
                    break
                except Exception as e:
                    logger.error(f"Error in trading loop: {e}")
                    time.sleep(60)  # Wait before retrying
            
            return True
            
        except Exception as e:
            logger.error(f"Error starting live trading: {e}")
            return False
    
    def stop_live_trading(self):
        """Stop live trading"""
        try:
            self.is_running = False
            logger.info("Live trading stopped")
            
            # Close all positions (optional)
            # trading_engine.close_all_positions()
            
        except Exception as e:
            logger.error(f"Error stopping live trading: {e}")
    
    def show_status(self):
        """Show current bot status"""
        try:
            print("\n=== XAUUSD AI Trading Bot Status ===")
            
            # Market status
            market_open = trading_engine.is_market_open()
            print(f"Market Status: {'OPEN' if market_open else 'CLOSED'}")
            
            # Account info
            account_info = trading_engine.get_account_info()
            if account_info:
                print(f"Account Balance: ${account_info['balance']:,.2f}")
                print(f"Account Equity: ${account_info['equity']:,.2f}")
                print(f"Account Profit: ${account_info['profit']:,.2f}")
            
            # Open positions
            positions = trading_engine.get_open_positions()
            print(f"Open Positions: {len(positions)}")
            
            # Model status
            if MODEL_TYPE == "ensemble":
                print(f"Model Trained: {ensemble_model.is_trained}")
                print(f"Model Type: {MODEL_TYPE}")
            else:
                print(f"Model Trained: {ml_model.is_trained}")
                print(f"Model Type: {ml_model.model_type}")
            
            # Trading status
            print(f"Bot Running: {self.is_running}")
            print(f"Trading Disabled For Day: {self.disabled_for_day}")
            print(f"Last Processed Candle: {self.last_processed_candle}")
            print(f"Daily Trades: {trading_engine.daily_trades}")
            print(f"Daily P&L: ${trading_engine.daily_pnl:.2f}")
            
            print("=====================================\n")
            
        except Exception as e:
            logger.error(f"Error showing status: {e}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='XAUUSD AI Trading Bot')
    parser.add_argument('--mode', choices=['train', 'backtest', 'replay', 'live', 'status'],
                       default='status', help='Bot mode')
    parser.add_argument('--config', help='Configuration file path')
    parser.add_argument('--replay-delay', type=float, default=0.0,
                        help='Seconds to wait between candles in replay mode')
    parser.add_argument('--replay-max-steps', type=int, default=0,
                        help='Maximum candles to replay (0 = full dataset)')
    parser.add_argument('--replay-log-every', type=int, default=1,
                        help='Log replay progress every N candles')
    parser.add_argument('--replay-days', type=int, default=0,
                        help='Replay the last N days (overrides BACKTEST_START_DATE/BACKTEST_END_DATE)')
    
    args = parser.parse_args()
    
    # Initialize bot
    bot = XAUUSDTradingBot()
    
    try:
        if args.mode == 'train':
            logger.info("Starting model training mode...")
            success = bot.train_model()
            if success:
                logger.info("Training completed successfully")
            else:
                logger.error("Training failed")
                
        elif args.mode == 'backtest':
            logger.info("Starting backtest mode...")
            success = bot.run_backtest()
            if success:
                logger.info("Backtest completed successfully")
            else:
                logger.error("Backtest failed")

        elif args.mode == 'replay':
            logger.info("Starting replay mode...")
            replay_max_steps = args.replay_max_steps if args.replay_max_steps and args.replay_max_steps > 0 else None
            replay_log_every = max(1, int(args.replay_log_every))
            success = bot.run_replay(
                replay_delay=float(args.replay_delay),
                replay_max_steps=replay_max_steps,
                replay_log_every=replay_log_every,
                replay_days=(args.replay_days if args.replay_days and args.replay_days > 0 else None)
            )
            if success:
                logger.info("Replay completed successfully")
            else:
                logger.error("Replay failed")
                
        elif args.mode == 'live':
            logger.info("Starting live trading mode...")
            success = bot.start_live_trading()
            if not success:
                logger.error("Failed to start live trading")
                
        elif args.mode == 'status':
            bot.show_status()
            
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    finally:
        # Cleanup
        if bot.is_running:
            bot.stop_live_trading()
        # data_fetcher.disconnect()  # No longer needed
        trading_engine.disconnect()

if __name__ == "__main__":
    main() 
