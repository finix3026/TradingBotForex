"""
Check available MT5 data
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import *

def check_available_data():
    """Check what historical data is available in MT5"""
    
    # Initialize MT5
    if not mt5.initialize(
        login=int(MT5_LOGIN) if MT5_LOGIN else None,
        password=MT5_PASSWORD if MT5_PASSWORD else None,
        server=MT5_SERVER if MT5_SERVER else None,
        timeout=MT5_TIMEOUT
    ):
        print(f"MT5 initialization failed: {mt5.last_error()}")
        return
    
    # Select symbol
    if not mt5.symbol_select(SYMBOL, True):
        print(f"Failed to select {SYMBOL}")
        return
    
    print(f"Checking available data for {SYMBOL}...")
    
    # Try different date ranges
    test_ranges = [
        ("Last 30 days", datetime.now() - timedelta(days=30), datetime.now()),
        ("Last 90 days", datetime.now() - timedelta(days=90), datetime.now()),
        ("Last 180 days", datetime.now() - timedelta(days=180), datetime.now()),
        ("Last 365 days", datetime.now() - timedelta(days=365), datetime.now()),
        ("2024 data", datetime(2024, 1, 1), datetime(2024, 12, 31)),
        ("2023 data", datetime(2023, 1, 1), datetime(2023, 12, 31)),
        ("2022 data", datetime(2022, 1, 1), datetime(2022, 12, 31)),
    ]
    
    for name, start_date, end_date in test_ranges:
        try:
            rates = mt5.copy_rates_range(SYMBOL, mt5.TIMEFRAME_M5, start_date, end_date)
            if rates is not None and len(rates) > 0:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                print(f"✅ {name}: {len(df)} candles from {df['time'].min()} to {df['time'].max()}")
            else:
                print(f"❌ {name}: No data available")
        except Exception as e:
            print(f"❌ {name}: Error - {e}")
    
    # Check current data
    try:
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 1000)
        if rates is not None and len(rates) > 0:
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            print(f"✅ Current data: {len(df)} candles from {df['time'].min()} to {df['time'].max()}")
        else:
            print("❌ No current data available")
    except Exception as e:
        print(f"❌ Error getting current data: {e}")
    
    mt5.shutdown()

if __name__ == "__main__":
    check_available_data() 