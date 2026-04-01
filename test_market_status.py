"""
Test script to check market status detection
"""

import sys
import os
import logging

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import *
from execution.trading_engine import trading_engine

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def test_market_status():
    """Test market status detection"""
    print("=== TESTING MARKET STATUS DETECTION ===")
    
    try:
        # Test 1: Basic connection
        print("\n1. Testing basic connection...")
        if trading_engine.ensure_connection():
            print("✓ Connection successful")
        else:
            print("✗ Connection failed")
            return
        
        # Test 2: Get symbol info
        print("\n2. Testing symbol info...")
        import MetaTrader5 as mt5
        symbol_info = mt5.symbol_info(SYMBOL)
        if symbol_info:
            print(f"✓ Symbol info: {symbol_info.name}")
            print(f"  Trade mode: {symbol_info.trade_mode}")
            print(f"  Point: {symbol_info.point}")
            print(f"  Digits: {symbol_info.digits}")
            print(f"  Spread: {symbol_info.spread}")
        else:
            print("✗ Failed to get symbol info")
            return
        
        # Test 3: Get current tick
        print("\n3. Testing current tick...")
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick:
            print(f"✓ Current tick:")
            print(f"  Bid: {tick.bid}")
            print(f"  Ask: {tick.ask}")
            print(f"  Spread: {tick.ask - tick.bid}")
            print(f"  Time: {tick.time}")
        else:
            print("✗ Failed to get current tick")
            return
        
        # Test 4: Get current price
        print("\n4. Testing current price...")
        current_price = trading_engine.get_current_price()
        if current_price:
            print(f"✓ Current price: {current_price}")
        else:
            print("✗ Failed to get current price")
            return
        
        # Test 5: Standard market open check
        print("\n5. Testing standard market open check...")
        is_open = trading_engine.is_market_open()
        print(f"Standard check result: {'OPEN' if is_open else 'CLOSED'}")
        
        # Test 6: Force market open check
        print("\n6. Testing force market open check...")
        force_open = trading_engine.force_market_open_check()
        print(f"Force check result: {'OPEN' if force_open else 'CLOSED'}")
        
        # Test 7: Account info
        print("\n7. Testing account info...")
        account_info = trading_engine.get_account_info()
        if account_info:
            print(f"✓ Account info:")
            print(f"  Balance: ${account_info['balance']:,.2f}")
            print(f"  Equity: ${account_info['equity']:,.2f}")
            print(f"  Profit: ${account_info['profit']:,.2f}")
        else:
            print("✗ Failed to get account info")
        
        print("\n=== MARKET STATUS TEST COMPLETE ===")
        
    except Exception as e:
        print(f"✗ Error during testing: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")

if __name__ == "__main__":
    test_market_status() 