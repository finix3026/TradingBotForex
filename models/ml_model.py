"""
Machine Learning model module for XAUUSD AI trading bot
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import joblib
import logging
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras for LSTM
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. LSTM models will be disabled.")

from config import *
from features.feature_engineer import feature_engineer

logger = logging.getLogger(__name__)

class MLModel:
    def __init__(self, model_type=MODEL_TYPE):
        self.model_type = model_type
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.is_trained = False
        self.model_path = f"models/{model_type}_model.pkl"
        self.scaler_path = f"models/{model_type}_scaler.pkl"
        
    def prepare_data(self, df, test_size=0.2, random_state=42):
        """Prepare data for training"""
        # Get feature columns
        self.feature_columns = [col for col in df.columns if col not in ['target', 'time']]
        
        # Split features and target
        X = df[self.feature_columns]
        y = df['target']
        
        # Time series split (more appropriate for financial data)
        split_idx = int(len(df) * (1 - test_size))
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        logger.info(f"Features: {len(self.feature_columns)}")
        
        return X_train, X_test, y_train, y_test
    
    def create_xgboost_model(self):
        """Create XGBoost model"""
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        return model
    
    def create_random_forest_model(self):
        """Create Random Forest model"""
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        return model
    
    def create_gradient_boosting_model(self):
        """Create Gradient Boosting model"""
        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        )
        return model
    
    def create_logistic_regression_model(self):
        """Create Logistic Regression model"""
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            n_jobs=-1
        )
        return model
    
    def create_lstm_model(self, input_shape):
        """Create LSTM neural network model"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM models")
        
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            BatchNormalization(),
            
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            BatchNormalization(),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            BatchNormalization(),
            
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def prepare_lstm_data(self, X, y, sequence_length=10):
        """Prepare data for LSTM (sequence-based)"""
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(X)):
            X_sequences.append(X.iloc[i-sequence_length:i].values)
            y_sequences.append(y.iloc[i])
        
        return np.array(X_sequences), np.array(y_sequences)
    
    def train_model(self, df):
        """Train the ML model"""
        df = df.sort_index(); df.index = pd.to_datetime(df.index)
        end_date = pd.Timestamp.now() - pd.Timedelta(days=0)
        start_date = end_date - pd.Timedelta(days=365)
        df = df[(df.index >= start_date) & (df.index < end_date)]
        logger.info(f"Training data start: {df.index.min()}")
        logger.info(f"Training data end  : {df.index.max()}")

        logger.info(f"Training {self.model_type} model...")
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(df)
        
        if self.model_type == 'lstm':
            # LSTM requires sequence data
            sequence_length = 10
            X_train_seq, y_train_seq = self.prepare_lstm_data(X_train, y_train, sequence_length)
            X_test_seq, y_test_seq = self.prepare_lstm_data(X_test, y_test, sequence_length)
            
            # Scale data
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train_seq.reshape(-1, X_train_seq.shape[-1]))
            X_train_scaled = X_train_scaled.reshape(X_train_seq.shape)
            
            X_test_scaled = self.scaler.transform(X_test_seq.reshape(-1, X_test_seq.shape[-1]))
            X_test_scaled = X_test_scaled.reshape(X_test_seq.shape)
            
            # Create and train LSTM model
            self.model = self.create_lstm_model((sequence_length, X_train.shape[1]))
            
            callbacks = [
                EarlyStopping(patience=10, restore_best_weights=True),
                ReduceLROnPlateau(patience=5, factor=0.5)
            ]
            
            history = self.model.fit(
                X_train_scaled, y_train_seq,
                validation_data=(X_test_scaled, y_test_seq),
                epochs=100,
                batch_size=32,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluate
            y_pred_proba = self.model.predict(X_test_scaled)
            y_pred = (y_pred_proba > 0.5).astype(int)
            
        else:
            # Traditional ML models
            # Scale features
            self.scaler = RobustScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Create model
            if self.model_type == 'xgboost':
                self.model = self.create_xgboost_model()
            elif self.model_type == 'random_forest':
                self.model = self.create_random_forest_model()
            elif self.model_type == 'gradient_boosting':
                self.model = self.create_gradient_boosting_model()
            elif self.model_type == 'logistic_regression':
                self.model = self.create_logistic_regression_model()
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
            
            # Train model
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
            y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        logger.info(f"Model Performance:")
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        
        # Feature importance (for tree-based models)
        if hasattr(self.model, 'feature_importances_'):
            importance_df = feature_engineer.get_feature_importance_ranking(
                self.model, self.feature_columns
            )
            logger.info("Top 10 Most Important Features:")
            for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
                logger.info(f"{i+1}. {row['feature']}: {row['importance']:.4f}")
        
        self.is_trained = True
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'y_test': y_test
        }
    
    def predict(self, df):
        """Make predictions on new data"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Prepare features
        X = df[self.feature_columns]
        
        if self.model_type == 'lstm':
            # Prepare sequence data
            sequence_length = 10
            if len(X) < sequence_length:
                raise ValueError(f"Need at least {sequence_length} data points for LSTM")
            
            X_seq = []
            for i in range(sequence_length, len(X) + 1):
                X_seq.append(X.iloc[i-sequence_length:i].values)
            
            X_seq = np.array(X_seq)
            X_scaled = self.scaler.transform(X_seq.reshape(-1, X_seq.shape[-1]))
            X_scaled = X_scaled.reshape(X_seq.shape)
            
            # Predict
            predictions = self.model.predict(X_scaled)
            probabilities = predictions.flatten()
            
        else:
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Predict
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            predictions = self.model.predict(X_scaled)
        
        return probabilities, predictions
    
    def save_model(self):
        """Save trained model and scaler"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Save model
        if self.model_type == 'lstm':
            self.model.save(f"models/{self.model_type}_model.h5")
        else:
            joblib.dump(self.model, self.model_path)
        
        # Save scaler
        joblib.dump(self.scaler, self.scaler_path)
        
        # Save feature columns
        joblib.dump(self.feature_columns, f"models/{self.model_type}_features.pkl")
        
        logger.info(f"Model saved to {self.model_path}")
    
    def load_model(self):
        """Load trained model and scaler"""
        try:
            # Load model
            if self.model_type == 'lstm':
                self.model = tf.keras.models.load_model(f"models/{self.model_type}_model.h5")
            else:
                self.model = joblib.load(self.model_path)
            
            # Load scaler
            self.scaler = joblib.load(self.scaler_path)
            
            # Load feature columns
            self.feature_columns = joblib.load(f"models/{self.model_type}_features.pkl")
            
            self.is_trained = True
            logger.info(f"Model loaded from {self.model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def get_prediction_confidence(self, probabilities):
        """Get prediction confidence scores"""
        # Convert probabilities to confidence scores
        confidence = np.abs(probabilities - 0.5) * 2  # Scale to 0-1
        return confidence

# Global instance
ml_model = MLModel() 