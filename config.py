"""
Configuration file for XAUUSD AI Trading Bot (MT5 ONLY, advanced, pre-CSV)
"""

import os
from dotenv import load_dotenv
from datetime import datetime, timedelta

load_dotenv()

# Trading Configuration
SYMBOL = "XAUUSD.pc"
LOT_SIZE = 10# Increased lot size for higher profits
DAILY_RISK_LIMIT = 0.02  # 2% daily risk limit (capital-preservation mode)
MAX_DAILY_TRADES = 12  # Cap trade frequency in recovery mode

# MT5 Configuration
MT5_LOGIN = os.getenv('MT5_LOGIN', '')
MT5_PASSWORD = os.getenv('MT5_PASSWORD', '')
MT5_SERVER = os.getenv('MT5_SERVER', '')
MT5_TIMEOUT = 60000

# Data Configuration
TIMEFRAME = "M15"  # 15-minute timeframe
LOOKBACK_PERIOD = 10000  # Number of candles to fetch
FEATURE_WINDOW = 24  # Window for feature calculation

# Model Configuration
MODEL_TYPE = "ensemble"  # Options: ensemble, xgboost, random_forest, lstm
TRAINING_DAYS = 365  # 1 year of historical data for training
PREDICTION_THRESHOLD = 0.17 # Confidence threshold for trades (0-1)
PROB_MARGIN = 0.20  # Minimum required separation between class probabilities (raw difference)

# Fallback / Risk tuning
FALLBACK_LOT_FACTOR = 0.1  # Lot size multiplier when using fallback strategies (e.g., RSI)
MAX_DAILY_LOSS_PERCENT = DAILY_RISK_LIMIT  # Enforce daily loss kill switch as a percent of balance

# Confidence-adaptive exits
# When enabled, SL/TP adapt to model confidence:
# - lower confidence => tighter SL and closer TP
# - higher confidence => wider SL allowance and farther TP target
CONFIDENCE_ADAPTIVE_TP_SL = True
CONFIDENCE_SL_MIN_MULT = 0.85   # Applied near threshold confidence
CONFIDENCE_SL_MAX_MULT = 1.25   # Applied near confidence=1.0
CONFIDENCE_TP_RR_MIN = 1.60     # TP/SL ratio near threshold confidence
CONFIDENCE_TP_RR_MAX = 3.20     # TP/SL ratio near confidence=1.0

# Risk Management
RISK_PER_TRADE_PERCENT = 0.004  # 0.4% of account balance risk per trade (recovery mode)
MAX_ORDER_LOT = 0.50  # Hard cap on per-order lot size
PIP_SIZE = 0.01  # Price increment that defines one pip for XAUUSD (1 pip = 0.01)
PIP_VALUE = 1.0  # USD per pip for XAUUSD per 1.0 lot (1 pip = $1 for 1.0 lot; 0.1 lot = $0.1)
# For convenience, 1 price unit (1.00) == 100 pips => 1 price unit move = 100 * PIP_VALUE per 1 lot = $100
STOP_LOSS_PIPS = 300  # Baseline SL in pips (minimum before dynamic adjustments)
TAKE_PROFIT_PIPS = 200 # Take profit in pips (1:2 ratio)
TRAILING_STOP_PIPS = 120  # Trailing stop loss in pips
TRAILING_START_PIPS = 150  # Start trailing after stronger profit buffer
TRAILING_MIN_TRADE_AGE_SECONDS = 90  # Do not trail until position has been open this long
TRAILING_MIN_STEP_PIPS = 25  # Minimum SL improvement required before sending another trailing update
MAX_SLIPPAGE = 20  # Maximum slippage in points

# ATR/SL caps to avoid excessive SLs from outlier ATR spikes
MAX_SL_PIPS = 600  # Maximum SL size in pips to avoid excessive conservative sizing

# Swing-based SL buffer (pips below swing low/high for structural SL)
CANDLE_BUFFER_PIPS = 50  # Buffer below swing low / above swing high for SL placement

# Stronger SL sizing controls (reduce same-candle stop-outs)
MIN_SL_ATR_MULT = 1.2  # Enforce SL >= ATR * this multiplier
MIN_SL_BASE_PIPS = 300  # Hard floor for SL in pips (Gold volatility baseline)
STOP_LEVEL_BUFFER_PIPS = 20  # Extra buffer beyond spread + broker stop level

# Entry timing safety
CANDLE_OPEN_COOLDOWN_SECONDS = 90  # Wait after new candle opens before trading (1-2 min)
TREND_FILTER_NEUTRAL_BAND_PIPS = 80  # MA50 neutral zone width for trend filter (in pips)
ALLOW_COUNTER_TREND_ON_HIGH_CONFIDENCE = False  # Disable counter-trend entries in recovery mode
COUNTER_TREND_CONFIDENCE_THRESHOLD = 0.60  # Threshold if counter-trend is re-enabled

# Volatility filter: only skip if ATR exceeds this multiple of the recent ATR percentile
VOLATILITY_FILTER_MULTIPLIER = 2.0  # e.g. 2.0 means ATR must be > 2Ã—90th-percentile ATR to skip trades

# ATR smoothing (reduce sensitivity to single-candle spikes)
ATR_SMOOTH = True  # Enable ATR smoothing
ATR_SMOOTH_METHOD = 'ema'  # 'ema' or 'median'
ATR_SMOOTH_PERIOD = 3  # Smoothing window/span (for EMA or rolling median)

# Fallbacks & diagnostics
FALLBACK_ATR_PIPS = 10  # default ATR when calculation fails
DIAGNOSTIC_PLOTS = True  # Save ATR hist/time-series plots after backtest

#
# Trading Hours (UTC)
TRADING_START_HOUR = 0  # 24-hour format
TRADING_END_HOUR = 24

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = "trading_bot.log"

# Backtesting
# Set backtest dates to last 6 months from today
today = datetime.now()
BACKTEST_END_DATE = today.strftime("%Y-%m-%d")
BACKTEST_START_DATE = (today - timedelta(days=30)).strftime("%Y-%m-%d")
BACKTEST_INITIAL_BALANCE = 5000
