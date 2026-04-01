"""
Feature engineering module for XAUUSD AI trading bot
"""

import pandas as pd
import numpy as np
import ta
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator, WilliamsRIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice
import logging
from config import *

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self):
        self.feature_columns = []
    
    def add_price_features(self, df):
        """Add basic price-based features"""
        # Price changes
        df['price_change'] = df['close'].pct_change()
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        
        # Price levels
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - np.maximum(df['open'], df['close'])
        df['lower_shadow'] = np.minimum(df['open'], df['close']) - df['low']
        
        # Rolling statistics
        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df['close'].rolling(window=window).mean()
            df[f'ema_{window}'] = df['close'].ewm(span=window).mean()
            df[f'std_{window}'] = df['close'].rolling(window=window).std()
            df[f'min_{window}'] = df['low'].rolling(window=window).min()
            df[f'max_{window}'] = df['high'].rolling(window=window).max()
            
            # Price relative to moving averages
            df[f'price_vs_sma_{window}'] = df['close'] / df[f'sma_{window}'] - 1
            df[f'price_vs_ema_{window}'] = df['close'] / df[f'ema_{window}'] - 1
        
        return df
    
    def add_technical_indicators(self, df):
        """Add technical analysis indicators"""
        # Trend indicators
        df['macd'] = MACD(df['close']).macd()
        df['macd_signal'] = MACD(df['close']).macd_signal()
        df['macd_histogram'] = MACD(df['close']).macd_diff()
        
        # Momentum indicators
        df['rsi'] = RSIIndicator(df['close']).rsi()
        df['stoch_k'] = StochasticOscillator(df['high'], df['low'], df['close']).stoch()
        df['stoch_d'] = StochasticOscillator(df['high'], df['low'], df['close']).stoch_signal()
        df['williams_r'] = WilliamsRIndicator(df['high'], df['low'], df['close']).williams_r()
        
        # Volatility indicators
        bb = BollingerBands(df['close'])
        df['bb_upper'] = bb.bollinger_hband()
        df['bb_middle'] = bb.bollinger_mavg()
        df['bb_lower'] = bb.bollinger_lband()
        df['bb_width'] = bb.bollinger_wband()
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        df['atr'] = AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
        
        # Volume indicators
        if 'volume' in df.columns:
            df['vwap'] = VolumeWeightedAveragePrice(high=df['high'], low=df['low'], 
                                                   close=df['close'], volume=df['volume']).volume_weighted_average_price()
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        return df
    
    def add_advanced_features(self, df):
        """Add advanced features for ML models"""
        # Price action patterns
        df['doji'] = ((abs(df['close'] - df['open']) / (df['high'] - df['low'])) < 0.1).astype(int)
        df['hammer'] = ((df['lower_shadow'] > 2 * df['body_size']) & 
                       (df['upper_shadow'] < df['body_size'])).astype(int)
        df['shooting_star'] = ((df['upper_shadow'] > 2 * df['body_size']) & 
                              (df['lower_shadow'] < df['body_size'])).astype(int)
        
        # Support and resistance levels
        for window in [20, 50]:
            df[f'support_{window}'] = df['low'].rolling(window=window).min()
            df[f'resistance_{window}'] = df['high'].rolling(window=window).max()
            df[f'price_vs_support_{window}'] = (df['close'] - df[f'support_{window}']) / df[f'support_{window}']
            df[f'price_vs_resistance_{window}'] = (df['close'] - df[f'resistance_{window}']) / df[f'resistance_{window}']
        
        # Volatility features
        df['volatility_ratio'] = df['atr'] / df['close']
        df['volatility_change'] = df['atr'].pct_change()
        
        # Momentum features
        for period in [5, 10, 20]:
            df[f'momentum_{period}'] = df['close'] / df['close'].shift(period) - 1
            df[f'roc_{period}'] = ((df['close'] - df['close'].shift(period)) / 
                                  df['close'].shift(period)) * 100
        
        # Crossovers
        df['sma_cross'] = (df['sma_5'] > df['sma_20']).astype(int)
        df['ema_cross'] = (df['ema_5'] > df['ema_20']).astype(int)
        df['macd_cross'] = (df['macd'] > df['macd_signal']).astype(int)
        
        return df
    
    def add_time_features(self, df):
        """Add time-based features"""
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        
        # Market session features
        df['asian_session'] = ((df['hour'] >= 0) & (df['hour'] < 8)).astype(int)
        df['london_session'] = ((df['hour'] >= 8) & (df['hour'] < 16)).astype(int)
        df['ny_session'] = ((df['hour'] >= 13) & (df['hour'] < 21)).astype(int)
        
        # Weekend gap
        df['weekend_gap'] = df['close'].shift(1) - df['open']
        
        return df
    
    def add_lag_features(self, df, target_col='close'):
        """Add lagged features"""
        for lag in [1, 2, 3, 5, 10]:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
            df[f'{target_col}_return_lag_{lag}'] = df[target_col].pct_change(lag)
        
        return df
    
    def create_target_variable(self, df, horizon=1, method='direction'):
        """Create target variable for ML model"""
        if method == 'direction':
            # Binary classification: 1 for price increase, 0 for decrease
            df['target'] = (df['close'].shift(-horizon) > df['close']).astype(int)
        elif method == 'return':
            # Regression: predict future return
            df['target'] = df['close'].shift(-horizon) / df['close'] - 1
        elif method == 'volatility':
            # Predict volatility
            df['target'] = df['close'].rolling(window=horizon).std().shift(-horizon)
        
        return df
    
    def engineer_features(self, df, target_horizon=1, target_method='direction'):
        """Advanced MT5-only feature engineering pipeline (pre-CSV, high-performance)."""
        logger.info("Starting feature engineering...")
        
        # Standardize all column names to lowercase for consistency
        df.columns = [col.lower() for col in df.columns]

        # Only keep columns that exist in MT5 data
        allowed_cols = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume', 'volume']
        df = df[[col for col in df.columns if col in allowed_cols]]

        # Basic price features
        df['price_change'] = df['close'].pct_change()
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_shadow'] = df['high'] - np.maximum(df['open'], df['close'])
        df['lower_shadow'] = np.minimum(df['open'], df['close']) - df['low']

        # Rolling statistics (classic windows)
        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df['close'].rolling(window=window).mean()
            df[f'ema_{window}'] = df['close'].ewm(span=window).mean()
            df[f'std_{window}'] = df['close'].rolling(window=window).std()
            df[f'min_{window}'] = df['low'].rolling(window=window).min()
            df[f'max_{window}'] = df['high'].rolling(window=window).max()
            df[f'price_vs_sma_{window}'] = df['close'] / df[f'sma_{window}'] - 1
            df[f'price_vs_ema_{window}'] = df['close'] / df[f'ema_{window}'] - 1

        # Core technical indicators
        from ta.trend import SMAIndicator, EMAIndicator, MACD
        from ta.momentum import RSIIndicator
        from ta.volatility import AverageTrueRange
        df['rsi'] = RSIIndicator(df['close']).rsi()
        macd = MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_histogram'] = macd.macd_diff()
        df['atr'] = AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()

        # Advanced features
        df = self.add_advanced_features(df)
        df = self.add_time_features(df)
        df = self.add_lag_features(df)

        # Create target variable
        df = self.create_target_variable(df, target_horizon, target_method)

        # Remove rows with NaN values
        initial_rows = len(df)
        df = df.dropna()
        final_rows = len(df)

        logger.info(f"Feature engineering complete. Rows: {initial_rows} -> {final_rows}")
        logger.info(f"Total features: {len(df.columns)}")

        # Store feature column names (exclude target, time, and any duplicates)
        self.feature_columns = [col for col in df.columns if col not in ['target', 'time']]
        self.feature_columns = list(dict.fromkeys(self.feature_columns))

        return df
    
    def get_feature_importance_ranking(self, model, feature_names=None):
        """Get feature importance ranking from trained model"""
        if feature_names is None:
            feature_names = self.feature_columns
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
        else:
            return None
        
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance

# Global instance
feature_engineer = FeatureEngineer() 