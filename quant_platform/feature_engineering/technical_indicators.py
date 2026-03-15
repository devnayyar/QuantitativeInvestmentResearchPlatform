"""
Feature Engineering Module

Creates financial features and technical indicators for:
- Trading signal generation
- Factor analysis
- Machine learning models

Includes:
- Technical indicators (momentum, volatility, trend)
- Fundamental factors
- Macro features
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """
    Calculate technical indicators from OHLCV data.
    """
    
    @staticmethod
    def simple_moving_average(data: pd.Series, window: int = 20) -> pd.Series:
        """
        Simple Moving Average.
        
        Args:
            data: Price series
            window: Period for SMA
            
        Returns:
            SMA series
        """
        return data.rolling(window=window).mean()
    
    @staticmethod
    def exponential_moving_average(data: pd.Series, window: int = 20) -> pd.Series:
        """
        Exponential Moving Average.
        
        Args:
            data: Price series
            window: Period for EMA
            
        Returns:
            EMA series
        """
        return data.ewm(span=window, adjust=False).mean()
    
    @staticmethod
    def momentum(data: pd.Series, window: int = 10) -> pd.Series:
        """
        Momentum (Rate of Change).
        
        Args:
            data: Price series
            window: Period for calculation
            
        Returns:
            Momentum series
        """
        return data.diff(window) / data.shift(window)
    
    @staticmethod
    def rsi(data: pd.Series, window: int = 14) -> pd.Series:
        """
        Relative Strength Index.
        
        Args:
            data: Price series
            window: RSI period
            
        Returns:
            RSI series (0-100)
        """
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / (loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    @staticmethod
    def bollinger_bands(
        data: pd.Series,
        window: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands.
        
        Args:
            data: Price series
            window: Moving average window
            std_dev: Number of standard deviations
            
        Returns:
            Tuple of (upper_band, middle_band, lower_band)
        """
        middle = data.rolling(window=window).mean()
        std = data.rolling(window=window).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    @staticmethod
    def macd(
        data: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        MACD (Moving Average Convergence Divergence).
        
        Args:
            data: Price series
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            Tuple of (MACD, signal_line, histogram)
        """
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    @staticmethod
    def atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int = 14
    ) -> pd.Series:
        """
        Average True Range (volatility indicator).
        
        Args:
            high: High prices
            low: Low prices
            close: Close prices
            window: ATR period
            
        Returns:
            ATR series
        """
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=window).mean()
        
        return atr
    
    @staticmethod
    def volatility(data: pd.Series, window: int = 20) -> pd.Series:
        """
        Annualized volatility.
        
        Args:
            data: Returns or price series
            window: Look-back window
            
        Returns:
            Volatility series
        """
        if (data > 1).any():
            # Price data - convert to returns first
            returns = data.pct_change()
        else:
            # Already returns
            returns = data
        
        return returns.rolling(window=window).std() * np.sqrt(252)


class FundamentalFactors:
    """
    Fundamental financial factors.
    """
    
    @staticmethod
    def calculate_pe_ratio(price: float, earnings_per_share: float) -> float:
        """
        Price-to-Earnings ratio.
        
        Args:
            price: Current stock price
            earnings_per_share: EPS
            
        Returns:
            P/E ratio
        """
        if earnings_per_share <= 0:
            return np.nan
        return price / earnings_per_share
    
    @staticmethod
    def calculate_pb_ratio(price: float, book_value_per_share: float) -> float:
        """
        Price-to-Book ratio.
        
        Args:
            price: Current stock price
            book_value_per_share: BVPS
            
        Returns:
            P/B ratio
        """
        if book_value_per_share <= 0:
            return np.nan
        return price / book_value_per_share
    
    @staticmethod
    def calculate_dividend_yield(dividend_per_share: float, price: float) -> float:
        """
        Dividend Yield.
        
        Args:
            dividend_per_share: Annual dividend per share
            price: Current stock price
            
        Returns:
            Dividend yield
        """
        if price <= 0:
            return np.nan
        return dividend_per_share / price


class FactorFeatures:
    """
    Factor model features.
    """
    
    @staticmethod
    def calculate_market_beta(
        returns: pd.Series,
        market_returns: pd.Series,
        window: int = 252
    ) -> pd.Series:
        """
        Calculate rolling beta to market.
        
        Args:
            returns: Asset returns
            market_returns: Market returns
            window: Rolling window
            
        Returns:
            Beta series
        """
        covariance = returns.rolling(window).cov(market_returns)
        market_variance = market_returns.rolling(window).var()
        beta = covariance / (market_variance + 1e-8)
        
        return beta
    
    @staticmethod
    def get_size_factor(market_cap: pd.Series) -> pd.Series:
        """
        Size factor (SMB - Small Minus Big).
        
        Args:
            market_cap: Market capitalization series
            
        Returns:
            Size factor contribution
        """
        log_market_cap = np.log(market_cap)
        return log_market_cap - log_market_cap.mean()
    
    @staticmethod
    def get_value_factor(pb_ratio: pd.Series) -> pd.Series:
        """
        Value factor (HML - High Minus Low).
        
        Args:
            pb_ratio: Price-to-Book ratio series
            
        Returns:
            Value factor contribution
        """
        log_pb = np.log(pb_ratio)
        return log_pb - log_pb.mean()


class FeatureEngineer:
    """
    Comprehensive feature engineering for ML models.
    """
    
    def __init__(self):
        self.tech = TechnicalIndicators()
        self.fundamental = FundamentalFactors()
        self.factors = FactorFeatures()
    
    def create_technical_features(
        self,
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create technical indicator features.
        
        Args:
            data: OHLCV data
            
        Returns:
            DataFrame with technical features
        """
        features = pd.DataFrame(index=data.index)
        
        # Momentum indicators
        features['momentum_10d'] = self.tech.momentum(data['close'], 10)
        features['momentum_20d'] = self.tech.momentum(data['close'], 20)
        
        # Moving averages
        features['sma_20'] = self.tech.simple_moving_average(data['close'], 20)
        features['sma_50'] = self.tech.simple_moving_average(data['close'], 50)
        features['ema_20'] = self.tech.exponential_moving_average(data['close'], 20)
        
        # Prices relative to moving averages
        features['price_to_sma20'] = data['close'] / (features['sma_20'] + 1e-8)
        features['price_to_sma50'] = data['close'] / (features['sma_50'] + 1e-8)
        
        # RSI
        features['rsi_14'] = self.tech.rsi(data['close'], 14)
        
        # Bollinger Bands
        upper, middle, lower = self.tech.bollinger_bands(data['close'], 20)
        features['bb_position'] = (data['close'] - lower) / (upper - lower + 1e-8)
        features['bb_width'] = (upper - lower) / (middle + 1e-8)
        
        # MACD
        macd, signal, hist = self.tech.macd(data['close'])
        features['macd'] = macd
        features['macd_signal'] = signal
        features['macd_histogram'] = hist
        
        # ATR
        features['atr_14'] = self.tech.atr(data['high'], data['low'], data['close'], 14)
        
        # Volatility
        returns = data['close'].pct_change()
        features['volatility_20'] = self.tech.volatility(data['close'], 20)
        features['volatility_60'] = self.tech.volatility(data['close'], 60)
        
        # Volume features
        features['volume_sma'] = data['volume'].rolling(20).mean()
        features['volume_ratio'] = data['volume'] / (features['volume_sma'] + 1e-8)
        
        # High-Low range
        features['hl_range'] = (data['high'] - data['low']) / data['close']
        
        # Gap features
        features['gap'] = (data['open'] - data['close'].shift(1)) / data['close'].shift(1)
        
        logger.info(f"Created {len(features.columns)} technical features")
        return features
    
    def create_all_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive feature set.
        
        Args:
            data: OHLCV data
            
        Returns:
            DataFrame with all features
        """
        features = self.create_technical_features(data)
        
        # Calculate returns
        features['returns'] = data['close'].pct_change()
        features['log_returns'] = np.log(data['close'] / data['close'].shift(1))
        features['returns_squared'] = features['returns'] ** 2
        
        return features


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
    
    engineer = FeatureEngineer()
    features = engineer.create_all_features(data)
    
    print(f"Created {len(features.columns)} features")
    print(features.head())
