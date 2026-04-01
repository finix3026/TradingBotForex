"""
Debug script to identify why the trading bot isn't taking trades
"""

import sys
import os
import logging
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import *
from data.data_fetcher import fetch_combined_historical_data
from features.feature_engineer import feature_engineer
from models.ensemble_model import ensemble_model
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

def debug_data_fetching():
    """Debug data fetching"""
    print("\n=== DEBUGGING DATA FETCHING ===")
    try:
        df = fetch_combined_historical_data()
        if df is not None and not df.empty:
            print(f"✓ Data fetched successfully: {len(df)} rows")
            print(f"  Latest data: {df.index[-1]}")
            print(f"  Columns: {list(df.columns)}")
            return df
        else:
            print("✗ Failed to fetch data")
            return None
    except Exception as e:
        print(f"✗ Error fetching data: {e}")
        return None

def debug_feature_engineering(df):
    """Debug feature engineering"""
    print("\n=== DEBUGGING FEATURE ENGINEERING ===")
    try:
        if df is None or df.empty:
            print("✗ No data to engineer features from")
            return None
        
        df_features = feature_engineer.engineer_features(df)
        if df_features is not None and not df_features.empty:
            print(f"✓ Features engineered successfully: {len(df_features)} rows")
            print(f"  Feature columns: {[col for col in df_features.columns if col not in ['target', 'time']]}")
            return df_features
        else:
            print("✗ Failed to engineer features")
            return None
    except Exception as e:
        print(f"✗ Error engineering features: {e}")
        return None

def debug_model_loading():
    """Debug model loading"""
    print("\n=== DEBUGGING MODEL LOADING ===")
    try:
        if MODEL_TYPE == "ensemble":
            model_loaded = ensemble_model.load_ensemble()
            if model_loaded:
                print("✓ Ensemble model loaded successfully")
                print(f"  Model trained: {ensemble_model.is_trained}")
                return True
            else:
                print("✗ Failed to load ensemble model")
                return False
        else:
            print("✗ Model type not supported in debug script")
            return False
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

def debug_trading_signal(df_features):
    """Debug trading signal generation"""
    print("\n=== DEBUGGING TRADING SIGNAL ===")
    try:
        if df_features is None or df_features.empty:
            print("✗ No data for signal generation")
            return None, None
        
        # Get latest data point
        latest_data = df_features.iloc[-1:]
        
        if MODEL_TYPE == "ensemble" and ensemble_model.is_trained:
            probabilities, predictions = ensemble_model.predict(latest_data)
            if probabilities is not None and predictions is not None:
                confidence = ensemble_model.get_prediction_confidence(probabilities)[0]
                prediction = predictions[0]
                print(f"✓ Signal generated: Prediction={prediction}, Confidence={confidence:.4f}")
                print(f"  Probabilities: {probabilities}")
                return prediction, confidence
            else:
                print("✗ Model prediction returned None")
                return None, None
        else:
            print("✗ Model not available for prediction")
            return None, None
    except Exception as e:
        print(f"✗ Error generating trading signal: {e}")
        return None, None

def debug_market_status():
    """Debug market status"""
    print("\n=== DEBUGGING MARKET STATUS ===")
    try:
        is_open = trading_engine.is_market_open()
        print(f"Market status: {'OPEN' if is_open else 'CLOSED'}")
        
        # Get current price
        current_price = trading_engine.get_current_price()
        if current_price:
            print(f"Current price: {current_price}")
        else:
            print("✗ Could not get current price")
        
        return is_open
    except Exception as e:
        print(f"✗ Error checking market status: {e}")
        return False

def debug_trading_engine():
    """Debug trading engine"""
    print("\n=== DEBUGGING TRADING ENGINE ===")
    try:
        print(f"Connected: {trading_engine.connected}")
        print(f"Symbol info: {trading_engine.symbol_info}")
        
        # Get account info
        account_info = trading_engine.get_account_info()
        if account_info:
            print(f"Account balance: ${account_info['balance']:,.2f}")
            print(f"Account equity: ${account_info['equity']:,.2f}")
            print(f"Account profit: ${account_info['profit']:,.2f}")
        else:
            print("✗ Could not get account info")
        
        # Get open positions
        positions = trading_engine.get_open_positions()
        print(f"Open positions: {len(positions)}")
        
        return True
    except Exception as e:
        print(f"✗ Error debugging trading engine: {e}")
        return False

def debug_prediction_threshold():
    """Debug prediction threshold"""
    print("\n=== DEBUGGING PREDICTION THRESHOLD ===")
    print(f"PREDICTION_THRESHOLD: {PREDICTION_THRESHOLD}")
    print(f"MODEL_TYPE: {MODEL_TYPE}")
    print(f"MAX_DAILY_TRADES: {MAX_DAILY_TRADES}")
    print(f"DAILY_RISK_LIMIT: {DAILY_RISK_LIMIT}")

def main():
    """Main debug function"""
    print("=== XAUUSD TRADING BOT DEBUG SCRIPT ===")
    print(f"Debug started at: {datetime.now()}")
    
    # Debug each component
    df = debug_data_fetching()
    df_features = debug_feature_engineering(df)
    model_loaded = debug_model_loading()
    market_open = debug_market_status()
    trading_ok = debug_trading_engine()
    debug_prediction_threshold()
    
    if df_features is not None and model_loaded:
        signal, confidence = debug_trading_signal(df_features)
        
        print("\n=== SUMMARY ===")
        print(f"Data available: {'✓' if df is not None else '✗'}")
        print(f"Features available: {'✓' if df_features is not None else '✗'}")
        print(f"Model loaded: {'✓' if model_loaded else '✗'}")
        print(f"Market open: {'✓' if market_open else '✗'}")
        print(f"Trading engine OK: {'✓' if trading_ok else '✗'}")
        print(f"Signal generated: {'✓' if signal is not None else '✗'}")
        
        if signal is not None and confidence is not None:
            print(f"Signal: {signal} (1=BUY, 0=SELL)")
            print(f"Confidence: {confidence:.4f}")
            print(f"Threshold: {PREDICTION_THRESHOLD}")
            print(f"Should trade: {'✓' if confidence >= PREDICTION_THRESHOLD else '✗'}")
    
    print("\n=== DEBUG COMPLETE ===")

if __name__ == "__main__":
    main() 