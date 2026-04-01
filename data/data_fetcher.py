"""
Data fetching module for MT5 XAUUSD trading bot (MT5 ONLY, advanced, pre-CSV)
"""

import pandas as pd
import logging
from datetime import datetime, timedelta
from config import TRAINING_DAYS, TIMEFRAME

# Setup logging with a default level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_mt5_last_180_days(symbol="XAUUSD.pc", timeframe=TIMEFRAME):
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Skipping MT5 data fetch.")
        return pd.DataFrame()
    reused_session = mt5.terminal_info() is not None
    if not reused_session:
        if not mt5.initialize():
            logger.error("MT5 initialization failed")
            return pd.DataFrame()
    end = datetime.now()
    start = end - timedelta(days=TRAINING_DAYS)
    mt5_tf = _map_timeframe_to_mt5(timeframe)
    if mt5_tf is None:
        logger.error(f"Unsupported timeframe: {timeframe}")
        mt5.shutdown()
        return pd.DataFrame()
    rates = mt5.copy_rates_range(symbol, mt5_tf, start, end)
    if not reused_session:
        mt5.shutdown()
    if rates is None or len(rates) == 0:
        logger.error("No MT5 data fetched")
        return pd.DataFrame()
    df_mt5 = pd.DataFrame(rates)
    df_mt5['Date'] = pd.to_datetime(df_mt5['time'], unit='s')
    df_mt5.set_index('Date', inplace=True)
    # Ensure all required columns are present and named correctly
    for col in ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']:
        if col not in df_mt5.columns:
            df_mt5[col] = 0
    df_mt5 = df_mt5[['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']]
    df_mt5.columns = ['Open', 'High', 'Low', 'Close', 'tick_volume', 'spread', 'real_volume']
    # Add Volume column for compatibility (use tick_volume)
    df_mt5['Volume'] = df_mt5['tick_volume']
    logger.info(f"Fetched MT5 candles using timeframe={timeframe}")
    return df_mt5

def fetch_combined_historical_data():
    df_mt5 = fetch_mt5_last_180_days(timeframe=TIMEFRAME)
    if not df_mt5.empty:
        logger.info(f"Fetched {len(df_mt5)} historical candles for XAUUSD from MT5 for last {TRAINING_DAYS} days")
        return df_mt5.copy()
    else:
        logger.error("No MT5 data available for training/backtesting.")
        return pd.DataFrame()

def fetch_historical_data(start_date, end_date):
    df_mt5 = fetch_mt5_last_180_days(timeframe=TIMEFRAME)
    data = df_mt5.loc[start_date:end_date].copy()
    if data is None or data.empty:
        logger.error("No MT5 data found for the given range")
        return None
    logger.info(f"Fetched {len(data)} historical candles for XAUUSD from MT5")
    return data

def _map_timeframe_to_mt5(tf):
    """Map string timeframe like 'M15' to MT5 timeframe constant."""
    try:
        import MetaTrader5 as mt5
    except Exception:
        return None

    mapping = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'M30': mt5.TIMEFRAME_M30,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1
    }
    return mapping.get(tf, mt5.TIMEFRAME_M5)


def fetch_recent_candles(count=200, symbol="XAUUSD.pc", timeframe=TIMEFRAME):
    """Fetch the most recent `count` candles from MT5 using an efficient API call."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Skipping recent candle fetch.")
        return pd.DataFrame()

    reused_session = mt5.terminal_info() is not None
    if not reused_session:
        if not mt5.initialize():
            logger.error("MT5 initialization failed for recent fetch")
            return pd.DataFrame()

    mt5_tf = _map_timeframe_to_mt5(timeframe)
    try:
        rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, count)
    except Exception as e:
        logger.error(f"Error fetching recent candles: {e}")
        if not reused_session:
            mt5.shutdown()
        return pd.DataFrame()

    if not reused_session:
        mt5.shutdown()
    if rates is None or len(rates) == 0:
        logger.error("No recent candles fetched from MT5")
        return pd.DataFrame()

    df = pd.DataFrame(rates)
    df['Date'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('Date', inplace=True)
    for col in ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']:
        if col not in df.columns:
            df[col] = 0
    df = df[['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']]
    df.columns = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
    df['Volume'] = df['tick_volume']
    logger.info(f"Fetched {len(df)} recent candles for {symbol} ({timeframe})")
    return df.copy()
