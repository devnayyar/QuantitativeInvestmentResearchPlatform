"""
Portfolio Optimization Module

Implements modern portfolio theory and optimization algorithms:
- Mean-Variance Optimization
- Efficient Frontier
- Risk Parity
- Black-Litterman Model

Optimizes asset allocation to maximize risk-adjusted returns.
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
from typing import Dict, Tuple, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MeanVarianceOptimizer:
    """
    Mean-Variance Optimization (Markowitz).
    
    Minimizes portfolio variance for a target return or
    maximizes Sharpe ratio.
    """
    
    def __init__(self, returns: pd.DataFrame, cov_matrix: pd.DataFrame = None):
        """
        Initialize optimizer.
        
        Args:
            returns: DataFrame of historical returns (assets as columns)
            cov_matrix: Covariance matrix (calculated from returns if None)
        """
        self.returns = returns
        self.mean_returns = returns.mean()
        
        if cov_matrix is None:
            self.cov_matrix = returns.cov()
        else:
            self.cov_matrix = cov_matrix
        
        self.n_assets = len(self.mean_returns)
    
    def _portfolio_performance(self, weights: np.ndarray) -> Tuple[float, float]:
        """Calculate portfolio return and volatility."""
        portfolio_return = np.sum(weights * self.mean_returns) * 252
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix * 252, weights)))
        return portfolio_return, portfolio_std
    
    def _negative_sharpe_ratio(self, weights: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Negative Sharpe ratio (for minimization)."""
        p_return, p_std = self._portfolio_performance(weights)
        return -(p_return - risk_free_rate) / p_std if p_std > 0 else 0
    
    def _portfolio_variance(self, weights: np.ndarray) -> float:
        """Calculate portfolio variance."""
        return np.dot(weights.T, np.dot(self.cov_matrix, weights))
    
    def min_variance_portfolio(self) -> Dict:
        """
        Find minimum variance portfolio.
        
        Returns:
            Dictionary with weights and performance
        """
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        init_guess = np.array([1 / self.n_assets] * self.n_assets)
        
        result = minimize(
            self._portfolio_variance,
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        p_return, p_std = self._portfolio_performance(weights)
        
        return {
            'weights': weights,
            'return': p_return,
            'volatility': p_std,
            'sharpe_ratio': (p_return - 0.02) / p_std if p_std > 0 else 0
        }
    
    def max_sharpe_portfolio(self, risk_free_rate: float = 0.02) -> Dict:
        """
        Find maximum Sharpe ratio portfolio.
        
        Args:
            risk_free_rate: Risk-free rate for Sharpe calculation
            
        Returns:
            Dictionary with weights and performance
        """
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        init_guess = np.array([1 / self.n_assets] * self.n_assets)
        
        result = minimize(
            lambda w: self._negative_sharpe_ratio(w, risk_free_rate),
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        p_return, p_std = self._portfolio_performance(weights)
        
        return {
            'weights': weights,
            'return': p_return,
            'volatility': p_std,
            'sharpe_ratio': (p_return - risk_free_rate) / p_std if p_std > 0 else 0
        }
    
    def efficient_frontier(self, num_portfolios: int = 100) -> pd.DataFrame:
        """
        Calculate efficient frontier.
        
        Args:
            num_portfolios: Number of portfolios to generate
            
        Returns:
            DataFrame with frontier points
        """
        min_var_port = self.min_variance_portfolio()
        max_return = self.mean_returns.max() * 252
        
        target_returns = np.linspace(min_var_port['return'], max_return, num_portfolios)
        
        frontier_volatilities = []
        frontier_returns = []
        frontier_weights = []
        
        for target_return in target_returns:
            constraints = (
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x: np.sum(x * self.mean_returns) * 252 - target_return}
            )
            bounds = tuple((0, 1) for _ in range(self.n_assets))
            init_guess = np.array([1 / self.n_assets] * self.n_assets)
            
            result = minimize(
                self._portfolio_variance,
                init_guess,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                weights = result.x
                p_return, p_std = self._portfolio_performance(weights)
                frontier_returns.append(p_return)
                frontier_volatilities.append(p_std)
                frontier_weights.append(weights)
        
        frontier_df = pd.DataFrame({
            'return': frontier_returns,
            'volatility': frontier_volatilities
        })
        
        logger.info(f"Calculated efficient frontier with {len(frontier_df)} points")
        return frontier_df


class RiskParityPortfolio:
    """
    Risk Parity Portfolio.
    
    Allocates portfolio so each asset contributes equally to risk.
    """
    
    @staticmethod
    def calculate_weights(cov_matrix: pd.DataFrame) -> np.ndarray:
        """
        Calculate risk parity weights.
        
        Args:
            cov_matrix: Covariance matrix
            
        Returns:
            Risk parity weights
        """
        # Inverse volatilities as initial weights
        volatilities = np.sqrt(np.diag(cov_matrix))
        inv_vol = 1 / volatilities
        
        # Normalize
        weights = inv_vol / np.sum(inv_vol)
        
        return weights


class BlackLittermanModel:
    """
    Black-Litterman Model.
    
    Combines market implied returns with investor views
    to create adjusted expected returns.
    """
    
    def __init__(self,
                 market_returns: np.ndarray,
                 cov_matrix: np.ndarray,
                 market_cap_weights: np.ndarray,
                 risk_aversion: float = 2.5):
        """
        Initialize Black-Litterman model.
        
        Args:
            market_returns: Market return expectations
            cov_matrix: Return covariance matrix
            market_cap_weights: Market capitalization weights
            risk_aversion: Risk aversion coefficient
        """
        self.market_returns = market_returns
        self.cov_matrix = cov_matrix
        self.weights = market_cap_weights
        self.risk_aversion = risk_aversion
    
    def implied_returns(self) -> np.ndarray:
        """Calculate implied market returns."""
        return self.risk_aversion * self.cov_matrix @ self.weights
    
    def update_with_views(self,
                         view_matrix: np.ndarray,
                         view_returns: np.ndarray,
                         view_confidence: float = 0.5) -> np.ndarray:
        """
        Update expected returns with investor views.
        
        Args:
            view_matrix: Matrix linking views to assets
            view_returns: Expected returns from views
            view_confidence: Confidence in views (0-1)
            
        Returns:
            Adjusted expected returns
        """
        implied_ret = self.implied_returns()
        
        # Calculate posterior returns
        tau = 1 / len(self.weights)
        omega = view_confidence * view_matrix @ self.cov_matrix @ view_matrix.T
        
        P_transpose = view_matrix.T
        uncertainty = np.linalg.inv(tau * self.cov_matrix)
        observation_precision = np.linalg.inv(omega)
        
        posterior_cov_inv = uncertainty + P_transpose @ observation_precision @ view_matrix
        posterior_cov = np.linalg.inv(posterior_cov_inv)
        
        posterior_mean = posterior_cov @ (
            uncertainty @ implied_ret +
            P_transpose @ observation_precision @ view_returns
        )
        
        return posterior_mean


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-01-01', freq='D')
    
    # Generate sample return data for 4 assets
    assets = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
    returns_data = pd.DataFrame(
        np.random.multivariate_normal(
            mean=[0.0003, 0.00035, 0.0002, 0.00025],
            cov=[[0.0002, 0.00008, 0.00007, 0.00006],
                 [0.00008, 0.00025, 0.00006, 0.00005],
                 [0.00007, 0.00006, 0.00020, 0.00004],
                 [0.00006, 0.00005, 0.00004, 0.00015]],
            size=len(dates)
        ),
        columns=assets,
        index=dates
    )
    
    # Optimize
    optimizer = MeanVarianceOptimizer(returns_data)
    
    max_sharpe = optimizer.max_sharpe_portfolio()
    print(f"Max Sharpe Portfolio: {dict(zip(assets, max_sharpe['weights']))}")
    print(f"Return: {max_sharpe['return']:.2%}, Volatility: {max_sharpe['volatility']:.2%}")
    print(f"Sharpe Ratio: {max_sharpe['sharpe_ratio']:.2f}")
