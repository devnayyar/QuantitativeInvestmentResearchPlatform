"""
ML Alpha Engine Module

Machine Learning models for alpha prediction:
- XGBoost
- LightGBM
- LSTM (Deep Learning)

Predicts expected returns based on features.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import logging

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class XGBoostAlpha:
    """
    XGBoost model for alpha prediction.
    """
    
    def __init__(self, params: Dict = None):
        """
        Initialize XGBoost model.
        
        Args:
            params: XGBoost parameters
        """
        if not HAS_XGBOOST:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
        
        self.params = params or {
            'objective': 'binary:logistic',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
        
        self.model = None
        self.scaler = StandardScaler()
    
    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              test_size: float = 0.2,
              eval_metric: str = 'logloss') -> Dict:
        """
        Train XGBoost model.
        
        Args:
            X: Feature DataFrame
            y: Target series (1 for positive returns, 0 for negative)
            test_size: Test split ratio
            eval_metric: Evaluation metric
            
        Returns:
            Dictionary with training metrics
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train.fillna(0))
        X_test_scaled = self.scaler.transform(X_test.fillna(0))
        
        # Train model
        self.model = xgb.XGBClassifier(**self.params)
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            early_stopping_rounds=10,
            verbose=False
        )
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_pred_proba),
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
        
        logger.info(f"XGBoost Training Complete: AUC = {metrics['auc_roc']:.3f}")
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        X_scaled = self.scaler.transform(X.fillna(0))
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance.
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            return pd.DataFrame()
        
        importance = self.model.feature_importances_
        sorted_idx = np.argsort(importance)[::-1]
        
        return pd.DataFrame({
            'feature': range(len(importance)),
            'importance': importance[sorted_idx]
        })


class LightGBMAlpha:
    """
    LightGBM model for alpha prediction.
    """
    
    def __init__(self, params: Dict = None):
        """
        Initialize LightGBM model.
        
        Args:
            params: LightGBM parameters
        """
        if not HAS_LIGHTGBM:
            raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
        
        self.params = params or {
            'objective': 'binary',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        
        self.model = None
        self.scaler = StandardScaler()
    
    def train(self,
              X: pd.DataFrame,
              y: pd.Series,
              test_size: float = 0.2) -> Dict:
        """
        Train LightGBM model.
        
        Args:
            X: Feature DataFrame
            y: Target series
            test_size: Test split ratio
            
        Returns:
            Training metrics
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train.fillna(0))
        X_test_scaled = self.scaler.transform(X_test.fillna(0))
        
        # Create datasets
        train_data = lgb.Dataset(X_train_scaled, label=y_train)
        test_data = lgb.Dataset(X_test_scaled, label=y_test, reference=train_data)
        
        # Train model
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=100,
            valid_sets=[test_data],
            early_stopping_rounds=10
        )
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_pred_binary = (y_pred > 0.5).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred_binary),
            'auc_roc': roc_auc_score(y_test, y_pred),
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
        
        logger.info(f"LightGBM Training Complete: AUC = {metrics['auc_roc']:.3f}")
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        X_scaled = self.scaler.transform(X.fillna(0))
        return self.model.predict(X_scaled)


class LSTMAlpha:
    """
    LSTM model for sequential alpha prediction.
    Requires TensorFlow/Keras.
    """
    
    def __init__(self, sequence_length: int = 20, hidden_units: int = 64):
        """
        Initialize LSTM model.
        
        Args:
            sequence_length: Number of time steps
            hidden_units: LSTM hidden units
        """
        try:
            from tensorflow import keras
            self.keras = keras
            HAS_KERAS = True
        except ImportError:
            logger.warning("TensorFlow not installed")
            HAS_KERAS = False
        
        self.sequence_length = sequence_length
        self.hidden_units = hidden_units
        self.model = None
        self.scaler = StandardScaler()
    
    def create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM.
        
        Args:
            data: Input data
            
        Returns:
            X, y sequences
        """
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              epochs: int = 50) -> Dict:
        """
        Train LSTM model.
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            epochs: Number of epochs
            
        Returns:
            Training metrics
        """
        try:
            self.model = self.keras.Sequential([
                self.keras.layers.LSTM(self.hidden_units, activation='relu',
                                      input_shape=(self.sequence_length, X_train.shape[2])),
                self.keras.layers.Dense(32, activation='relu'),
                self.keras.layers.Dense(1, activation='sigmoid')
            ])
            
            self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=32,
                validation_split=0.2,
                verbose=0
            )
            
            return {
                'final_loss': history.history['loss'][-1],
                'final_accuracy': history.history['accuracy'][-1]
            }
        
        except Exception as e:
            logger.error(f"Error training LSTM: {e}")
            return {}


class AlphaModelEnsemble:
    """
    Ensemble of multiple alpha models.
    """
    
    def __init__(self, models: list = None, weights: list = None):
        """
        Initialize ensemble.
        
        Args:
            models: List of trained models
            weights: Weights for each model
        """
        self.models = models or []
        
        if weights is None:
            weights = [1.0 / len(self.models)] * len(self.models)
        
        self.weights = np.array(weights) / np.sum(weights)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate ensemble predictions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Ensemble predictions
        """
        predictions = np.zeros(len(X))
        
        for model, weight in zip(self.models, self.weights):
            pred = model.predict(X)
            predictions += weight * pred
        
        return predictions


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Generate sample features and target
    n_samples = 252
    X = pd.DataFrame(np.random.randn(n_samples, 10))
    y = pd.Series((np.random.randn(n_samples) > 0).astype(int))
    
    # Train XGBoost if available
    if HAS_XGBOOST:
        xgb_model = XGBoostAlpha()
        metrics = xgb_model.train(X, y)
        print(f"XGBoost Metrics: {metrics}")
