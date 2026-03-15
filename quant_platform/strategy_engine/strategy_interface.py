"""
Strategy Engine Module

Provides base interface and implementations for trading strategies.

Strategies generate trading signals (long/short/hold) based on:
- Technical indicators
- Factor exposures
- ML predictions
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Strategies must implement:
    - generate_signals(): Return trading signals
    - get_name(): Strategy name
    """
    
    def __init__(self, name: str):
        self.name = name
        self.signals = None
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals.
        
        Args:
            data: OHLCV data with features
            
        Returns:
            DataFrame with 'signal' column (1=long, -1=short, 0=neutral)
        """
        pass
    
    def get_name(self) -> str:
        """Return strategy name."""
        return self.name
    
    def validate_signals(self, signals: pd.DataFrame) -> bool:
        """
        Validate signal values.
        
        Args:
            signals: Signal DataFrame
            
        Returns:
            True if valid
        """
        if 'signal' not in signals.columns:
            logger.error("'signal' column required")
            return False
        
        valid_vals = {-1, 0, 1}
        if not signals['signal'].isin(valid_vals).all():
            logger.error("Signals must be -1, 0, or 1")
            return False
        
        return True


class MomentumStrategy(BaseStrategy):
    """
    Momentum strategy using rate of change and moving averages.
    
    Buy signal: Price > 50-day MA and momentum > 0
    Sell signal: Price < 50-day MA and momentum < 0
    """
    
    def __init__(self, 
                 fast_period: int = 20,
                 slow_period: int = 50,
                 momentum_period: int = 10):
        super().__init__("Momentum Strategy")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.momentum_period = momentum_period
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate momentum-based signals."""
        signals = pd.DataFrame(index=data.index)
        
        # Calculate moving averages
        data['sma_fast'] = data['close'].rolling(self.fast_period).mean()
        data['sma_slow'] = data['close'].rolling(self.slow_period).mean()
        
        # Calculate momentum
        data['momentum'] = data['close'].diff(self.momentum_period)
        
        # Generate signals
        signals['signal'] = 0
        
        # Long signals
        long_cond = (data['close'] > data['sma_fast']) & (data['sma_fast'] > data['sma_slow']) & (data['momentum'] > 0)
        signals.loc[long_cond, 'signal'] = 1
        
        # Short signals
        short_cond = (data['close'] < data['sma_fast']) & (data['sma_fast'] < data['sma_slow']) & (data['momentum'] < 0)
        signals.loc[short_cond, 'signal'] = -1
        
        self.signals = signals
        return signals


class MeanReversionStrategy(BaseStrategy):
    """
    Mean reversion strategy using Bollinger Bands.
    
    Buy signal: Price below lower Bollinger Band
    Sell signal: Price above upper Bollinger Band
    """
    
    def __init__(self, window: int = 20, std_dev: float = 2.0):
        super().__init__("Mean Reversion Strategy")
        self.window = window
        self.std_dev = std_dev
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate mean reversion signals."""
        signals = pd.DataFrame(index=data.index)
        
        # Calculate Bollinger Bands
        sma = data['close'].rolling(self.window).mean()
        std = data['close'].rolling(self.window).std()
        
        upper_band = sma + (self.std_dev * std)
        lower_band = sma - (self.std_dev * std)
        
        # Generate signals
        signals['signal'] = 0
        
        # Buy when price touches lower band
        signals.loc[data['close'] < lower_band, 'signal'] = 1
        
        # Sell when price touches upper band
        signals.loc[data['close'] > upper_band, 'signal'] = -1
        
        self.signals = signals
        return signals


class FactorStrategy(BaseStrategy):
    """
    Factor-based long-short strategy.
    
    Long: Assets with high factor exposure
    Short: Assets with low factor exposure
    """
    
    def __init__(self, factor_name: str = 'momentum', quantiles: Tuple = (0.2, 0.8)):
        super().__init__(f"Factor Strategy ({factor_name})")
        self.factor_name = factor_name
        self.quantiles = quantiles
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate factor-based signals."""
        signals = pd.DataFrame(index=data.index)
        
        if self.factor_name not in data.columns:
            logger.error(f"Factor {self.factor_name} not found in data")
            signals['signal'] = 0
            return signals
        
        factor_values = data[self.factor_name]
        
        # Get quantiles
        lower_q = factor_values.quantile(self.quantiles[0])
        upper_q = factor_values.quantile(self.quantiles[1])
        
        signals['signal'] = 0
        signals.loc[factor_values > upper_q, 'signal'] = 1
        signals.loc[factor_values < lower_q, 'signal'] = -1
        
        self.signals = signals
        return signals


class MLSignalStrategy(BaseStrategy):
    """
    Machine Learning based signals.
    
    Uses ML model predictions to generate signals.
    """
    
    def __init__(self, model=None, threshold: float = 0.5):
        super().__init__("ML Signal Strategy")
        self.model = model
        self.threshold = threshold
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate ML-based signals."""
        signals = pd.DataFrame(index=data.index)
        
        if self.model is None:
            logger.warning("No model provided, returning neutral signals")
            signals['signal'] = 0
            return signals
        
        try:
            # Prepare features (assume all columns except 'signal' are features)
            feature_cols = [col for col in data.columns if col not in ['signal', 'close']]
            features = data[feature_cols].dropna()
            
            # Get predictions
            predictions = self.model.predict_proba(features.fillna(0))[:, 1]
            
            signals['signal'] = 0
            signals.loc[features.index, 'signal'] = np.where(
                predictions > self.threshold,
                1,
                np.where(predictions < (1 - self.threshold), -1, 0)
            )
        
        except Exception as e:
            logger.error(f"Error generating ML signals: {e}")
            signals['signal'] = 0
        
        self.signals = signals
        return signals


class StrategyComposite(BaseStrategy):
    """
    Composite strategy combining multiple strategies.
    """
    
    def __init__(self, strategies: List[BaseStrategy], weights: List[float] = None):
        super().__init__("Composite Strategy")
        self.strategies = strategies
        
        if weights is None:
            weights = [1.0 / len(strategies)] * len(strategies)
        self.weights = np.array(weights) / sum(weights)
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Combine signals from multiple strategies."""
        composite_signal = pd.DataFrame(index=data.index)
        composite_signal['signal'] = 0.0
        
        for strategy, weight in zip(self.strategies, self.weights):
            signals = strategy.generate_signals(data)
            composite_signal['signal'] += signals['signal'] * weight
        
        # Convert to discrete signals
        composite_signal['signal'] = np.sign(composite_signal['signal'])
        
        self.signals = composite_signal
        return composite_signal


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252)
    price = 100 + np.cumsum(np.random.normal(0, 2, 252))
    
    data = pd.DataFrame({
        'date': dates,
        'open': price - 1,
        'high': price + 2,
        'low': price - 2,
        'close': price,
        'volume': np.random.randint(1000000, 10000000, 252)
    })
    
    # Test momentum strategy
    momentum_strat = MomentumStrategy()
    signals = momentum_strat.generate_signals(data)
    print(f"Momentum Strategy Signals:\n{signals.head()}")
    print(f"Signal value counts:\n{signals['signal'].value_counts()}")
