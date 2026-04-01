"""
Ensemble Model for XAUUSD AI Trading Bot
Combines multiple models for optimal performance
"""

import pandas as pd
import numpy as np
import sys
import os
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
import xgboost as xgb
import joblib
import logging
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# TensorFlow/Keras for LSTM
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LambdaCallback
    from tensorflow.keras.metrics import Precision, Recall
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. LSTM models will be disabled.")

from config import *
from features.feature_engineer import feature_engineer

logger = logging.getLogger(__name__)

class EnsembleModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        self.is_trained = False
        self.weights = {
            'xgboost': 0.40,  # Further increased weight for best performer
            'random_forest': 0.25,
            'gradient_boosting': 0.20,
            'logistic_regression': 0.10,
            'lstm': 0.05  # Minimal weight for LSTM
        }
        
    def create_xgboost_model(self):
        """Create optimized XGBoost model for XAUUSD with GPU support"""
        return xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False,
            tree_method='gpu_hist',         # Enable GPU
            predictor='gpu_predictor'       # Enable GPU
        )
    
    def create_random_forest_model(self):
        """Create optimized Random Forest model for XAUUSD"""
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
    
    def create_gradient_boosting_model(self):
        """Create optimized Gradient Boosting model for XAUUSD"""
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=20
        )
    
    def create_logistic_regression_model(self):
        """Create optimized Logistic Regression model for XAUUSD"""
        return LogisticRegression(
            C=0.1,
            max_iter=2000,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            solver='saga',
            penalty='elasticnet',
            l1_ratio=0.5
        )
    
    def create_lstm_model(self, input_shape):
        """Create optimized LSTM model for XAUUSD"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM models")
        
        model = Sequential([
            LSTM(256, return_sequences=True, input_shape=input_shape),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(128, return_sequences=True),
            Dropout(0.3),
            BatchNormalization(),
            
            LSTM(64, return_sequences=False),
            Dropout(0.3),
            BatchNormalization(),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            BatchNormalization(),
            
            Dense(16, activation='relu'),
            Dropout(0.2),
            
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', Precision(), Recall()]
        )
        
        return model
    
    def prepare_lstm_data(self, X, y, sequence_length=20):
        """Prepare data for LSTM with longer sequences for XAUUSD"""
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(X)):
            X_sequences.append(X.iloc[i-sequence_length:i].values)
            y_sequences.append(y.iloc[i])
        
        return np.array(X_sequences), np.array(y_sequences)
    
    def train_ensemble(self, df):
        """Train ensemble of models"""
        logger.info("Training ensemble model for XAUUSD...")
        # --- DATE FILTER: EXCLUDE LAST 30 DAYS ---
        df = df.sort_index()
        df.index = pd.to_datetime(df.index)

        end_date = pd.Timestamp.now() - pd.Timedelta(days=0)
        start_date = end_date - pd.Timedelta(days=365)

        df = df[(df.index >= start_date) & (df.index < end_date)]

        logger.info(f"Training data start: {df.index.min()}")
        logger.info(f"Training data end  : {df.index.max()}")

        assert df.index.max() <= end_date
# --- END DATE FILTER ---

        # Prepare data
        self.feature_columns = [col for col in df.columns if col not in ['target', 'time']]
        X = df[self.feature_columns]
        y = df['target']
        
        # Time series split
        split_idx = int(len(df) * 0.8)
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        logger.info(f"Features: {len(self.feature_columns)}")
        
        # Train individual models
        self.train_individual_models(X_train, X_test, y_train, y_test)
        
        # Train ensemble
        self.train_voting_classifier(X_train, y_train)
        
        self.is_trained = True
        logger.info("Ensemble model training completed")
        
        return True
    
    def train_individual_models(self, X_train, X_test, y_train, y_test):
        """Train individual models"""
        try:
            # Scale data for traditional ML models
            scaler = RobustScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # 1. XGBoost
            logger.info("Training XGBoost...")
            xgb_model = self.create_xgboost_model()
            xgb_model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_test_scaled, y_test)],
                verbose=0
            )
            self.models['xgboost'] = xgb_model
            self.scalers['xgboost'] = scaler
            
            # 2. Random Forest
            logger.info("Training Random Forest...")
            rf_model = self.create_random_forest_model()
            rf_model.fit(X_train_scaled, y_train)
            self.models['random_forest'] = rf_model
            self.scalers['random_forest'] = scaler
            
            # 3. Gradient Boosting
            logger.info("Training Gradient Boosting...")
            gb_model = self.create_gradient_boosting_model()
            gb_model.fit(X_train_scaled, y_train)
            self.models['gradient_boosting'] = gb_model
            self.scalers['gradient_boosting'] = scaler
            
            # 4. Logistic Regression
            logger.info("Training Logistic Regression...")
            lr_model = self.create_logistic_regression_model()
            lr_model.fit(X_train_scaled, y_train)
            self.models['logistic_regression'] = lr_model
            self.scalers['logistic_regression'] = scaler
            
            # 5. LSTM (if available)
            if TENSORFLOW_AVAILABLE:
                logger.info("Training LSTM...")
                import time
                sequence_length = 20
                # Use only the last 50,000 rows for LSTM training
                X_lstm = X_train.iloc[-50000:]
                y_lstm = y_train.iloc[-50000:]
                X_train_seq, y_train_seq = self.prepare_lstm_data(X_lstm, y_lstm, sequence_length)
                X_test_seq, y_test_seq = self.prepare_lstm_data(X_test, y_test, sequence_length)

                # Define lstm_scaler before use
                lstm_scaler = StandardScaler()
                # Ensure X_train_seq and X_test_seq are numpy arrays (again, right before reshape)
                if not isinstance(X_train_seq, np.ndarray):
                    X_train_seq = np.array(X_train_seq)
                if not isinstance(X_test_seq, np.ndarray):
                    X_test_seq = np.array(X_test_seq)
                # Check for correct shape before reshape
                if X_train_seq.ndim != 3 or X_test_seq.ndim != 3:
                    logger.warning("LSTM training skipped: sequence data is not 3D (samples, sequence_length, features). Got shapes: "
                                   f"X_train_seq: {X_train_seq.shape}, X_test_seq: {X_test_seq.shape}")
                else:
                    # Now safe to reshape
                    X_train_scaled_seq = lstm_scaler.fit_transform(X_train_seq.reshape(-1, X_train_seq.shape[-1]))
                    X_train_scaled_seq = X_train_scaled_seq.reshape(X_train_seq.shape)

                    X_test_scaled_seq = lstm_scaler.transform(X_test_seq.reshape(-1, X_test_seq.shape[-1]))
                    X_test_scaled_seq = X_test_scaled_seq.reshape(X_test_seq.shape)

                # Create and train LSTM
                lstm_model = self.create_lstm_model((sequence_length, X_train.shape[1]))

                callbacks = [
                    EarlyStopping(patience=15, restore_best_weights=True),
                    ReduceLROnPlateau(patience=10, factor=0.5, min_lr=1e-6),
                    LambdaCallback(
                        on_epoch_end=lambda epoch, logs: print(f"LSTM Epoch {epoch+1}: loss={logs.get('loss'):.4f}, val_loss={logs.get('val_loss'):.4f}")
                    )
                ]

                logger.info("Starting LSTM model.fit() with verbose=1 (progress bar per epoch)...")
                start_time = time.time()
                history = lstm_model.fit(
                    X_train_scaled_seq, y_train_seq,
                    validation_data=(X_test_scaled_seq, y_test_seq),
                    epochs=150,
                    batch_size=32,
                    callbacks=callbacks,
                    verbose=1,
                    workers=4,
                    use_multiprocessing=True
                )
                elapsed = time.time() - start_time
                logger.info(f"LSTM training complete in {elapsed/60:.2f} minutes.")

                # Save the LSTM model and scaler
                lstm_model.save("models/ensemble_lstm_model.h5")
                import joblib
                joblib.dump(lstm_scaler, "models/ensemble_lstm_scaler.pkl")
                joblib.dump(sequence_length, "models/ensemble_lstm_config.pkl")
                logger.info("LSTM model and scaler saved to models/ensemble_lstm_model.h5 and models/ensemble_lstm_scaler.pkl")

                self.models['lstm'] = lstm_model
                self.scalers['lstm'] = lstm_scaler
                self.lstm_sequence_length = sequence_length
            
            # Evaluate individual models
            self.evaluate_individual_models(X_test, y_test)
            
        except Exception as e:
            logger.error(f"Error training individual models: {e}")
            raise
    
    def train_voting_classifier(self, X_train, y_train):
        """Train voting classifier ensemble"""
        try:
            # Create voting classifier with weights
            estimators = []
            for name, model in self.models.items():
                if name != 'lstm':  # LSTM handled separately
                    estimators.append((name, model))
            
            if len(estimators) >= 2:
                self.voting_classifier = VotingClassifier(
                    estimators=estimators,
                    voting='soft',
                    weights=[self.weights[name] for name, _ in estimators]
                )
                
                # Scale data for voting classifier
                scaler = RobustScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                
                self.voting_classifier.fit(X_train_scaled, y_train)
                self.scalers['voting'] = scaler
                logger.info("Voting classifier trained successfully")
            else:
                self.voting_classifier = None
                logger.warning("Not enough base models to train voting classifier. At least 2 required.")
        except Exception as e:
            self.voting_classifier = None
            logger.error(f"Error training voting classifier: {e}")
    
    def evaluate_individual_models(self, X_test, y_test):
        """Evaluate individual model performance"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        logger.info("=== Individual Model Performance ===")
        
        for name, model in self.models.items():
            if name == 'lstm':
                continue  # LSTM evaluated separately
            
            scaler = self.scalers[name]
            X_test_scaled = scaler.transform(X_test)
            
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                y_pred = model.predict(X_test_scaled)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            logger.info(f"{name.upper()}:")
            logger.info(f"  Accuracy: {accuracy:.4f}")
            logger.info(f"  Precision: {precision:.4f}")
            logger.info(f"  Recall: {recall:.4f}")
            logger.info(f"  F1-Score: {f1:.4f}")
    
    def predict(self, df):
        """Make ensemble predictions"""
        if not self.is_trained:
            raise ValueError("Ensemble model must be trained before making predictions")
        
        # Prepare features
        X = df[self.feature_columns]
        
        # Get predictions from all models
        predictions = {}
        probabilities = {}
        
        # Track which models have valid predictions
        valid_models = []
        
        for name, model in self.models.items():
            try:
                if name == 'lstm':
                    # Handle LSTM separately - only use if we have enough data
                    if len(X) < self.lstm_sequence_length:
                        logger.warning(f"Not enough data for LSTM (need {self.lstm_sequence_length}, have {len(X)})")
                        continue
                    
                    # Prepare LSTM sequences
                    X_seq = []
                    for i in range(self.lstm_sequence_length, len(X) + 1):
                        X_seq.append(X.iloc[i-self.lstm_sequence_length:i].values)
                    
                    X_seq = np.array(X_seq)
                    scaler = self.scalers['lstm']
                    X_scaled = scaler.transform(X_seq.reshape(-1, X_seq.shape[-1]))
                    X_scaled = X_scaled.reshape(X_seq.shape)
                    
                    pred_proba = model.predict(X_scaled)
                    lstm_predictions = (pred_proba > 0.5).astype(int).flatten()
                    lstm_probabilities = pred_proba.flatten()
                    
                    # Pad LSTM predictions to match original data length
                    # LSTM predictions start from index lstm_sequence_length
                    full_predictions = np.zeros(len(X))
                    full_probabilities = np.zeros(len(X))
                    
                    # Fill in LSTM predictions where available
                    # Ensure we don't exceed array bounds
                    end_idx = min(len(X), self.lstm_sequence_length + len(lstm_predictions))
                    full_predictions[self.lstm_sequence_length:end_idx] = lstm_predictions[:end_idx-self.lstm_sequence_length]
                    full_probabilities[self.lstm_sequence_length:end_idx] = lstm_probabilities[:end_idx-self.lstm_sequence_length]
                    
                    # For the first lstm_sequence_length points, use the first LSTM prediction
                    if len(lstm_predictions) > 0:
                        full_predictions[:self.lstm_sequence_length] = lstm_predictions[0]
                        full_probabilities[:self.lstm_sequence_length] = lstm_probabilities[0]
                    
                    predictions[name] = full_predictions
                    probabilities[name] = full_probabilities
                    valid_models.append(name)
                    
                else:
                    # Traditional ML models
                    scaler = self.scalers[name]
                    X_scaled = scaler.transform(X)
                    
                    if hasattr(model, 'predict_proba'):
                        pred_proba = model.predict_proba(X_scaled)[:, 1]
                        predictions[name] = model.predict(X_scaled)
                        probabilities[name] = pred_proba
                    else:
                        predictions[name] = model.predict(X_scaled)
                        probabilities[name] = np.zeros(len(X))
                    
                    valid_models.append(name)
                        
            except Exception as e:
                logger.warning(f"Error getting predictions from {name}: {e}")
                continue
        
        # Combine predictions using weighted average
        if probabilities and valid_models:
            logger.info(f"Models used for prediction: {valid_models}")
            # Calculate weighted probabilities
            weighted_probs = np.zeros(len(X))
            total_weight = 0
            
            for name in valid_models:
                if name in self.weights and name in probabilities:
                    weight = self.weights[name]
                    probs = probabilities[name]
                    weighted_probs += probs * weight
                    total_weight += weight
                    logger.info(f"  {name}: weight={weight}, prob={probs[0]:.4f}")
            
            if total_weight > 0:
                weighted_probs /= total_weight
                ensemble_predictions = (weighted_probs > 0.5).astype(int)
                logger.info(f"Final weighted probability: {weighted_probs[0]:.4f}")
            else:
                ensemble_predictions = np.zeros(len(X))
                weighted_probs = np.zeros(len(X))
        else:
            ensemble_predictions = np.zeros(len(X))
            weighted_probs = np.zeros(len(X))
        
        return weighted_probs, ensemble_predictions
    
    def get_prediction_confidence(self, probabilities):
        """Get prediction confidence scores"""
        # Convert probabilities to confidence scores
        confidence = np.abs(probabilities - 0.5) * 2  # Scale to 0-1
        return confidence
    
    def save_ensemble(self):
        """Save ensemble model"""
        if not self.is_trained:
            raise ValueError("Ensemble model must be trained before saving")
        
        try:
            # Save individual models
            for name, model in self.models.items():
                if name == 'lstm':
                    model.save(f"models/ensemble_{name}_model.h5")
                else:
                    joblib.dump(model, f"models/ensemble_{name}_model.pkl")
            
            # Save scalers
            for name, scaler in self.scalers.items():
                joblib.dump(scaler, f"models/ensemble_{name}_scaler.pkl")
            
            # Save voting classifier and scaler if trained
            if hasattr(self, 'voting_classifier') and self.voting_classifier is not None:
                joblib.dump(self.voting_classifier, "models/ensemble_voting_classifier.pkl")
                if 'voting' in self.scalers:
                    joblib.dump(self.scalers['voting'], "models/ensemble_voting_scaler.pkl")
                else:
                    logger.warning("Voting classifier scaler not found in scalers dict. Skipping save.")
            else:
                logger.warning("Voting classifier not trained. Skipping save.")
            
            # Save feature columns and weights
            joblib.dump(self.feature_columns, "models/ensemble_features.pkl")
            joblib.dump(self.weights, "models/ensemble_weights.pkl")
            
            if hasattr(self, 'lstm_sequence_length'):
                joblib.dump(self.lstm_sequence_length, "models/ensemble_lstm_config.pkl")
            
            logger.info("Ensemble model saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving ensemble model: {e}")
    
    def load_ensemble(self):
        """Load ensemble model"""
        try:
            # Load feature columns and weights
            self.feature_columns = joblib.load("models/ensemble_features.pkl")
            self.weights = joblib.load("models/ensemble_weights.pkl")
            
            # Load individual models
            model_names = ['xgboost', 'random_forest', 'gradient_boosting', 'logistic_regression']
            
            for name in model_names:
                try:
                    model_path = f"models/ensemble_{name}_model.pkl"
                    scaler_path = f"models/ensemble_{name}_scaler.pkl"
                    
                    if os.path.exists(model_path):
                        self.models[name] = joblib.load(model_path)
                        self.scalers[name] = joblib.load(scaler_path)
                except Exception as e:
                    logger.warning(f"Could not load {name} model: {e}")
            
            # Load LSTM if available
            if TENSORFLOW_AVAILABLE:
                try:
                    lstm_path = "models/ensemble_lstm_model.h5"
                    lstm_scaler_path = "models/ensemble_lstm_scaler.pkl"
                    lstm_config_path = "models/ensemble_lstm_config.pkl"
                    
                    if os.path.exists(lstm_path):
                        self.models['lstm'] = tf.keras.models.load_model(lstm_path)
                        self.scalers['lstm'] = joblib.load(lstm_scaler_path)
                        self.lstm_sequence_length = joblib.load(lstm_config_path)
                except Exception as e:
                    logger.warning(f"Could not load LSTM model: {e}")
            
            # Load voting classifier
            try:
                voting_path = "models/ensemble_voting_classifier.pkl"
                if os.path.exists(voting_path):
                    self.voting_classifier = joblib.load(voting_path)
                    self.scalers['voting'] = joblib.load("models/ensemble_voting_scaler.pkl")
            except Exception as e:
                logger.warning(f"Could not load voting classifier: {e}")
            
            self.is_trained = True
            logger.info("Ensemble model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading ensemble model: {e}")
            return False

# Global instance
ensemble_model = EnsembleModel() 