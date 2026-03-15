"""
Risk Analytics Module

Comprehensive risk analysis and measurement:
- Value at Risk (VaR)
- Conditional Value at Risk (CVaR)
- Volatility clustering
- Drawdown analysis
- Risk decomposition
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VaRModel:
    """
    Value at Risk calculation.
    """
    
    @staticmethod
    def historical_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Historical VaR (quantile-based).
        
        Args:
            returns: Series of returns
            confidence_level: Confidence level (0.95 for 5% VaR)
            
        Returns:
            VaR as percentage
        """
        return np.percentile(returns, (1 - confidence_level) * 100)
    
    @staticmethod
    def parametric_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Parametric VaR (assuming normal distribution).
        
        Args:
            returns: Series of returns
            confidence_level: Confidence level
            
        Returns:
            VaR as percentage
        """
        mean = returns.mean()
        std = returns.std()
        z_score = stats.norm.ppf(1 - confidence_level)
        return mean + z_score * std
    
    @staticmethod
    def cornish_fisher_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Cornish-Fisher VaR (accounts for skewness and kurtosis).
        
        Args:
            returns: Series of returns
            confidence_level: Confidence level
            
        Returns:
            VaR as percentage
        """
        mean = returns.mean()
        std = returns.std()
        skewness = stats.skew(returns)
        kurtosis = stats.kurtosis(returns)
        
        z = stats.norm.ppf(1 - confidence_level)
        z_adj = z + (z**2 - 1) / 6 * skewness + (z**3 - 3*z) / 24 * kurtosis
        
        return mean + z_adj * std


class CVaRModel:
    """
    Conditional Value at Risk (Expected Shortfall).
    """
    
    @staticmethod
    def expected_shortfall(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Expected Shortfall (average of returns worse than VaR).
        
        Args:
            returns: Series of returns
            confidence_level: Confidence level
            
        Returns:
            CVaR as percentage
        """
        var = VaRModel.historical_var(returns, confidence_level)
        return returns[returns <= var].mean()


class VolatilityModeling:
    """
    Volatility estimation and clustering.
    """
    
    @staticmethod
    def garch_volatility(returns: pd.Series, window: int = 252) -> pd.Series:
        """
        GARCH(1,1) volatility (simplified).
        
        Args:
            returns: Series of returns
            window: Estimation window
            
        Returns:
            Volatility series
        """
        try:
            from arch import arch_model
            
            model = arch_model(returns * 100, vol='Garch', p=1, q=1)
            res = model.fit(disp='off')
            volatility = res.conditional_volatility / 100
            
            return volatility
        
        except ImportError:
            logger.warning("arch library not installed, using exponential smoothing")
            return returns.ewm(span=window).std()
    
    @staticmethod
    def ewma_volatility(returns: pd.Series, span: int = 20) -> pd.Series:
        """
        Exponentially Weighted Moving Average volatility.
        
        Args:
            returns: Series of returns
            span: Decay parameter
            
        Returns:
            Volatility series
        """
        return returns.ewm(span=span).std() * np.sqrt(252)
    
    @staticmethod
    def realized_volatility(returns: pd.Series, window: int = 20) -> pd.Series:
        """
        Realized volatility (rolling standard deviation).
        
        Args:
            returns: Series of returns
            window: Window size
            
        Returns:
            Volatility series
        """
        return returns.rolling(window).std() * np.sqrt(252)


class DrawdownAnalysis:
    """
    Analyze portfolio drawdowns.
    """
    
    @staticmethod
    def calculate_drawdown(values: pd.Series) -> pd.Series:
        """
        Calculate drawdown from peak.
        
        Args:
            values: Series of portfolio values
            
        Returns:
            Drawdown series (as percentage)
        """
        cummax = values.expanding().max()
        drawdown = (values - cummax) / cummax
        return drawdown
    
    @staticmethod
    def maximum_drawdown(values: pd.Series) -> float:
        """
        Calculate maximum drawdown.
        
        Args:
            values: Series of portfolio values
            
        Returns:
            Maximum drawdown (as percentage)
        """
        drawdown = DrawdownAnalysis.calculate_drawdown(values)
        return drawdown.min()
    
    @staticmethod
    def underwater_plot_data(values: pd.Series) -> Tuple[pd.Series, Dict]:
        """
        Get data for underwater plot.
        
        Args:
            values: Series of portfolio values
            
        Returns:
            Drawdown series and statistics
        """
        drawdown = DrawdownAnalysis.calculate_drawdown(values)
        
        stats_dict = {
            'max_drawdown': drawdown.min(),
            'avg_drawdown': drawdown[drawdown < 0].mean(),
            'drawdown_duration': 0  # Simplified
        }
        
        return drawdown, stats_dict


class RiskDecomposition:
    """
    Decompose portfolio risk.
    """
    
    @staticmethod
    def marginal_contribution_to_risk(weights: np.ndarray,
                                      cov_matrix: np.ndarray) -> np.ndarray:
        """
        Marginal Contribution to Risk.
        
        Args:
            weights: Portfolio weights
            cov_matrix: Covariance matrix
            
        Returns:
            MCR for each asset
        """
        portfolio_vol = np.sqrt(weights @ cov_matrix @ weights)
        mcr = (cov_matrix @ weights) / portfolio_vol
        return mcr
    
    @staticmethod
    def contribution_to_risk(weights: np.ndarray,
                            cov_matrix: np.ndarray) -> np.ndarray:
        """
        Contribution to Risk (risk attribution).
        
        Args:
            weights: Portfolio weights
            cov_matrix: Covariance matrix
            
        Returns:
            CTR for each asset
        """
        mcr = RiskDecomposition.marginal_contribution_to_risk(weights, cov_matrix)
        ctr = weights * mcr
        return ctr
    
    @staticmethod
    def risk_by_factor(factor_exposures: np.ndarray,
                      factor_cov: np.ndarray) -> Dict:
        """
        Decompose risk by factors.
        
        Args:
            factor_exposures: Asset exposures to factors
            factor_cov: Factor covariance matrix
            
        Returns:
            Risk contribution by factor
        """
        factor_variance = np.diag(factor_exposures.T @ factor_cov @ factor_exposures)
        
        return {
            'factor_variance': factor_variance,
            'total_variance': np.sum(factor_variance)
        }


class CorrelationAnalysis:
    """
    Analyze correlation structure.
    """
    
    @staticmethod
    def rolling_correlation(returns: pd.DataFrame, window: int = 60) -> Dict:
        """
        Calculate rolling correlations.
        
        Args:
            returns: DataFrame of returns
            window: Rolling window
            
        Returns:
            Dictionary with correlation statistics
        """
        rolling_corr = returns.rolling(window).corr()
        
        return {
            'mean_correlation': rolling_corr.groupby(level=0).mean().mean().mean(),
            'max_correlation': rolling_corr.max().max(),
            'rolling_corr': rolling_corr
        }
    
    @staticmethod
    def stress_test(returns: pd.DataFrame, var_trigger: float = -0.02) -> Dict:
        """
        Scenario analysis - correlations under stress.
        
        Args:
            returns: DataFrame of returns
            var_trigger: Return threshold for stress
            
        Returns:
            Correlations during stress periods
        """
        stress_mask = returns.min(axis=1) < var_trigger
        stress_returns = returns[stress_mask]
        
        stress_corr = stress_returns.corr()
        normal_corr = returns[~stress_mask].corr()
        
        return {
            'stress_correlation': stress_corr,
            'normal_correlation': normal_corr,
            'correlation_increase': stress_corr - normal_corr
        }


if __name__ == "__main__":
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0.0003, 0.015, 252))
    portfolio_values = 100 * (1 + returns).cumprod()
    
    # Calculate risk metrics
    var_95 = VaRModel.historical_var(returns, 0.95)
    cvar_95 = CVaRModel.expected_shortfall(returns, 0.95)
    max_dd = DrawdownAnalysis.maximum_drawdown(portfolio_values)
    
    print(f"Value at Risk (95%): {var_95:.4f}")
    print(f"CVaR (95%): {cvar_95:.4f}")
    print(f"Maximum Drawdown: {max_dd:.4f}")
