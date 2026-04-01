"""
Test script for market open/closed detection functionality
"""

import sys
import os
import logging
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from execution.trading_engine import TradingEngine

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def test_market_check():
    """Test the market open/closed detection functionality"""
    try:
        print("=== Testing Market Open/Closed Detection ===")
        
        # Initialize trading engine
        engine = TradingEngine()
        
        if not engine.connected:
            print("❌ Failed to connect to MT5")
            return False
        
        print("✅ Successfully connected to MT5")
        
        # Test basic market status check
        print("\n--- Testing Basic Market Status Check ---")
        is_open = engine.is_market_open()
        print(f"Market is {'OPEN' if is_open else 'CLOSED'}")
        
        # Test current price retrieval
        print("\n--- Testing Current Price Retrieval ---")
        current_price = engine.get_current_price()
        if current_price:
            print(f"Current Bid: {current_price['bid']}")
            print(f"Current Ask: {current_price['ask']}")
            print(f"Spread: {current_price['ask'] - current_price['bid']:.2f}")
        else:
            print("❌ Failed to get current price")
        
        # Test account info
        print("\n--- Testing Account Info ---")
        account_info = engine.get_account_info()
        if account_info:
            print(f"Account Balance: ${account_info['balance']:,.2f}")
            print(f"Account Equity: ${account_info['equity']:,.2f}")
            print(f"Account Profit: ${account_info['profit']:,.2f}")
        else:
            print("❌ Failed to get account info")
        
        # Test market wait functionality (with shorter timeout for testing)
        print("\n--- Testing Market Wait Functionality ---")
        print("Testing with 2 retries and 10-second intervals...")
        
        # Temporarily modify retry settings for testing
        original_retry_interval = engine.market_check_retry_interval
        original_max_retries = engine.max_market_check_retries
        
        engine.market_check_retry_interval = 10  # 10 seconds for testing
        engine.max_market_check_retries = 2      # Only 2 retries for testing
        
        market_opened = engine.wait_for_market_open()
        print(f"Market wait result: {'SUCCESS' if market_opened else 'TIMEOUT'}")
        
        # Restore original settings
        engine.market_check_retry_interval = original_retry_interval
        engine.max_market_check_retries = original_max_retries
        
        # Test ensure market open before trade
        print("\n--- Testing Ensure Market Open Before Trade ---")
        can_trade = engine.ensure_market_open_before_trade()
        print(f"Can trade: {'YES' if can_trade else 'NO'}")
        
        print("\n=== Market Check Test Completed ===")
        return True
        
    except Exception as e:
        logger.error(f"Error in market check test: {e}")
        return False
    finally:
        # Cleanup
        if 'engine' in locals():
            engine.disconnect()

if __name__ == "__main__":
    test_market_check() 