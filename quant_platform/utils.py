"""
Utility functions for the Quantitative Platform.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DataUtils:
    """Data manipulation utilities."""
    
    @staticmethod
    def align_dataframes(dfs: List[pd.DataFrame], on: str = 'date') -> pd.DataFrame:
        """
        Align multiple dataframes by a common column.
        
        Args:
            dfs: List of dataframes
            on: Column to align on
            
        Returns:
            Aligned dataframe
        """
        result = dfs[0].set_index(on)
        
        for df in dfs[1:]:
            result = result.join(df.set_index(on), rsuffix=f'_{dfs.index(df)}')
        
        return result.reset_index()
    
    @staticmethod
    def create_pivot_table(data: pd.DataFrame, 
                          index: str, 
                          columns: str,
                          values: str) -> pd.DataFrame:
        """Create pivot table with proper handling."""
        return data.pivot_table(index=index, columns=columns, values=values)
    
    @staticmethod
    def resample_daily_to_monthly(data: pd.DataFrame) -> pd.DataFrame:
        """Convert daily data to monthly."""
        data = data.copy()
        data['date'] = pd.to_datetime(data['date'])
        data.set_index('date', inplace=True)
        return data.resample('M').last()


class PerformanceUtils:
    """Performance calculation utilities."""
    
    @staticmethod
    def calculate_cumulative_returns(returns: pd.Series) -> pd.Series:
        """Calculate cumulative returns."""
        return (1 + returns).cumprod() - 1
    
    @staticmethod
    def annualize_metric(metric: float, periods_per_year: int = 252) -> float:
        """Annualize a metric."""
        return metric * periods_per_year
    
    @staticmethod
    def calculate_returns_stats(returns: pd.Series) -> Dict:
        """Calculate return statistics."""
        return {
            'mean': returns.mean(),
            'std': returns.std(),
            'skew': returns.skew(),
            'kurtosis': returns.kurtosis(),
            'min': returns.min(),
            'max': returns.max()
        }


class PortfolioUtils:
    """Portfolio calculation utilities."""
    
    @staticmethod
    def calculate_portfolio_returns(
        weights: np.ndarray,
        returns: pd.DataFrame
    ) -> pd.Series:
        """Calculate portfolio returns."""
        return returns.dot(weights)
    
    @staticmethod
    def calculate_portfolio_variance(
        weights: np.ndarray,
        cov_matrix: np.ndarray
    ) -> float:
        """Calculate portfolio variance."""
        return weights @ cov_matrix @ weights
    
    @staticmethod
    def rebalance_portfolio(
        values: Dict[str, float],
        target_weights: Dict[str, float]
    ) -> Dict[str, float]:
        """Calculate rebalancing trades."""
        total_value = sum(values.values())
        current_weights = {k: v/total_value for k, v in values.items()}
        
        trades = {}
        for asset in target_weights:
            current_val = values.get(asset, 0)
            target_val = total_value * target_weights[asset]
            trades[asset] = target_val - current_val
        
        return trades


class TimeSeriesUtils:
    """Time series analysis utilities."""
    
    @staticmethod
    def calculate_rolling_correlation(
        series1: pd.Series,
        series2: pd.Series,
        window: int = 20
    ) -> pd.Series:
        """Calculate rolling correlation."""
        return series1.rolling(window).corr(series2)
    
    @staticmethod
    def calculate_autocorrelation(
        series: pd.Series,
        lags: int = 20
    ) -> Dict[int, float]:
        """Calculate autocorrelation."""
        return {i: series.autocorr(i) for i in range(1, lags + 1)}


class RiskUtils:
    """Risk calculation utilities."""
    
    @staticmethod
    def calculate_beta_exposure(
        asset_returns: pd.Series,
        factor_returns: pd.Series
    ) -> float:
        """Calculate beta to a factor."""
        covariance = asset_returns.cov(factor_returns)
        variance = factor_returns.var()
        return covariance / variance if variance > 0 else 0
    
    @staticmethod
    def calculate_diversification_ratio(
        weights: np.ndarray,
        volatilities: np.ndarray,
        portfolio_vol: float
    ) -> float:
        """Calculate diversification ratio."""
        weighted_vol = np.sum(weights * volatilities)
        return weighted_vol / portfolio_vol if portfolio_vol > 0 else 0


class FormatUtils:
    """Formatting utilities."""
    
    @staticmethod
    def format_percentage(value: float, decimals: int = 2) -> str:
        """Format as percentage."""
        return f"{value*100:.{decimals}f}%"
    
    @staticmethod
    def format_currency(value: float, currency: str = "$", decimals: int = 2) -> str:
        """Format as currency."""
        return f"{currency}{value:,.{decimals}f}"
    
    @staticmethod
    def format_dataframe_display(
        df: pd.DataFrame,
        percentages: List[str] = None,
        currency: List[str] = None
    ) -> pd.DataFrame:
        """Format dataframe for display."""
        df_display = df.copy()
        
        if percentages:
            for col in percentages:
                if col in df_display.columns:
                    df_display[col] = df_display[col].apply(
                        lambda x: FormatUtils.format_percentage(x)
                    )
        
        if currency:
            for col in currency:
                if col in df_display.columns:
                    df_display[col] = df_display[col].apply(
                        lambda x: FormatUtils.format_currency(x)
                    )
        
        return df_display
