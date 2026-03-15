"""
Monte Carlo Simulation Engine

Use cases:
- Value at Risk (VaR) estimation
- Portfolio stress testing
- Scenario analysis
- Portfolio forecasting
- Option pricing simulation (Black-Scholes)

Critical for realistic risk assessment.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MonteCarloSimulator:
    """Monte Carlo simulation for portfolio analysis."""
    
    def __init__(
        self,
        n_simulations: int = 10000,
        time_horizon_days: int = 252,
        random_seed: Optional[int] = None
    ):
        """
        Initialize Monte Carlo simulator.
        
        Args:
            n_simulations: Number of simulation paths
            time_horizon_days: Trading days to simulate
            random_seed: Random seed for reproducibility
        """
        self.n_simulations = n_simulations
        self.time_horizon_days = time_horizon_days
        self.random_seed = random_seed
        if random_seed:
            np.random.seed(random_seed)
    
    def geometric_brownian_motion(
        self,
        initial_price: float,
        expected_return: float,
        volatility: float,
        days: int
    ) -> np.ndarray:
        """
        Generate paths using Geometric Brownian Motion.
        
        dS = μ*S*dt + σ*S*dW
        
        Where:
        - μ = expected return (drift)
        - σ = volatility
        - dW = Wiener process increment
        
        Args:
            initial_price: Starting price
            expected_return: Annual return
            volatility: Annual volatility
            days: Number of days to simulate
            
        Returns:
            Array of shape (n_simulations, days) with price paths
        """
        dt = 1 / 252  # Daily timestep
        
        # Generate random increments
        dW = np.random.normal(
            0,
            np.sqrt(dt),
            size=(self.n_simulations, days)
        )
        
        # Initialize price paths
        prices = np.zeros((self.n_simulations, days + 1))
        prices[:, 0] = initial_price
        
        # Simulate price paths
        for t in range(1, days + 1):
            prices[:, t] = prices[:, t-1] * np.exp(
                (expected_return - 0.5 * volatility**2) * dt +
                volatility * dW[:, t-1]
            )
        
        return prices[:, 1:]  # Exclude initial price
    
    def simulate_portfolio(
        self,
        initial_portfolio_value: float,
        asset_returns: pd.Series,
        asset_volatilities: pd.Series,
        correlations: Optional[pd.DataFrame] = None,
        weights: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Simulate portfolio paths with correlation structure.
        
        Args:
            initial_portfolio_value: Starting portfolio value
            asset_returns: Expected daily returns
            asset_volatilities: Daily volatilities
            correlations: Correlation matrix
            weights: Portfolio weights
            
        Returns:
            (portfolio_paths, statistics)
        """
        n_assets = len(asset_returns)
        
        # Default equal weights
        if weights is None:
            weights = np.ones(n_assets) / n_assets
        
        # Default identity correlation
        if correlations is None:
            correlations = np.eye(n_assets)
        else:
            correlations = correlations.values
        
        # Cholesky decomposition for correlated random numbers
        L = np.linalg.cholesky(correlations)
        
        # Portfolio paths
        portfolio_values = np.zeros((self.n_simulations, self.time_horizon_days + 1))
        portfolio_values[:, 0] = initial_portfolio_value
        
        for t in range(1, self.time_horizon_days + 1):
            # Generate correlated random returns
            uncorr_returns = np.random.normal(
                0, 1, size=(self.n_simulations, n_assets)
            )
            
            # Apply correlation structure
            corr_returns = uncorr_returns @ L.T
            
            # Scale by volatility and add expected return
            daily_returns = (
                asset_returns.values * (1/252) +
                asset_volatilities.values * (1/np.sqrt(252)) * corr_returns
            )
            
            # Portfolio return = weighted average
            portfolio_return = np.sum(daily_returns * weights, axis=1)
            
            # Update portfolio value
            portfolio_values[:, t] = portfolio_values[:, t-1] * (1 + portfolio_return)
        
        # Calculate statistics
        stats = self._calculate_portfolio_stats(portfolio_values)
        
        return portfolio_values, stats
    
    def _calculate_portfolio_stats(
        self,
        portfolio_paths: np.ndarray
    ) -> Dict:
        """Calculate statistics from portfolio paths."""
        final_values = portfolio_paths[:, -1]
        
        return {
            'mean_final_value': np.mean(final_values),
            'median_final_value': np.median(final_values),
            'std_final_value': np.std(final_values),
            'min_final_value': np.min(final_values),
            'max_final_value': np.max(final_values),
            'percentile_5': np.percentile(final_values, 5),
            'percentile_25': np.percentile(final_values, 25),
            'percentile_75': np.percentile(final_values, 75),
            'percentile_95': np.percentile(final_values, 95)
        }
    
    def calculate_var(
        self,
        portfolio_paths: np.ndarray,
        confidence_level: float = 0.95,
        initial_value: float = 100000
    ) -> Dict:
        """
        Calculate Value at Risk (VaR) from simulation paths.
        
        VaR = worst case loss at given confidence level
        Example: 95% VaR of $5,000 means 95% chance
        of not losing more than $5,000
        
        Args:
            portfolio_paths: Simulated portfolio values
            confidence_level: Confidence level (0.95 = 95%)
            initial_value: Initial portfolio value
            
        Returns:
            VaR metrics
        """
        final_values = portfolio_paths[:, -1]
        returns = (final_values - initial_value) / initial_value
        
        # VaR as percentage
        var_pct = np.percentile(returns, (1 - confidence_level) * 100)
        var_dollar = initial_value * var_pct
        
        # CVaR (Expected Shortfall)
        cvar_pct = returns[returns <= np.percentile(returns, (1 - confidence_level) * 100)].mean()
        cvar_dollar = initial_value * cvar_pct
        
        return {
            'var_pct': var_pct,
            'var_dollar': var_dollar,
            'cvar_pct': cvar_pct,
            'cvar_dollar': cvar_dollar,
            'confidence_level': confidence_level
        }
    
    def calculate_drawdown_stats(
        self,
        portfolio_paths: np.ndarray
    ) -> Dict:
        """
        Calculate maximum drawdown statistics.
        
        Args:
            portfolio_paths: Simulated portfolio paths
            
        Returns:
            Drawdown statistics
        """
        max_drawdowns = []
        
        for path in portfolio_paths:
            running_max = np.maximum.accumulate(path)
            drawdown = (path - running_max) / running_max
            max_drawdown = np.min(drawdown)
            max_drawdowns.append(max_drawdown)
        
        max_drawdowns = np.array(max_drawdowns)
        
        return {
            'mean_max_drawdown': np.mean(max_drawdowns),
            'worst_max_drawdown': np.min(max_drawdowns),
            'std_max_drawdown': np.std(max_drawdowns),
            'percentile_95_max_drawdown': np.percentile(max_drawdowns, 95)
        }


class OptionPricingMonteCarlo:
    """Option pricing using Monte Carlo simulation."""
    
    @staticmethod
    def european_call(
        spot_price: float,
        strike_price: float,
        risk_free_rate: float,
        volatility: float,
        time_to_maturity: float,
        n_simulations: int = 10000
    ) -> Tuple[float, float]:
        """
        Price European call option using Monte Carlo.
        
        Formula: C = e^(-rT) * E[max(S_T - K, 0)]
        
        Args:
            spot_price: Current stock price
            strike_price: Option strike price
            risk_free_rate: Annual risk-free rate
            volatility: Annual volatility
            time_to_maturity: Years to maturity
            n_simulations: Number of paths
            
        Returns:
            (option_price, standard_error)
        """
        # Generate random paths
        dt = time_to_maturity
        dW = np.random.normal(0, np.sqrt(dt), n_simulations)
        
        # Simulate spot price at maturity
        S_T = spot_price * np.exp(
            (risk_free_rate - 0.5 * volatility**2) * dt +
            volatility * dW
        )
        
        # Payoff at maturity
        payoff = np.maximum(S_T - strike_price, 0)
        
        # Discount back
        option_price = np.exp(-risk_free_rate * time_to_maturity) * np.mean(payoff)
        std_error = np.std(payoff) / np.sqrt(n_simulations)
        
        return option_price, std_error
    
    @staticmethod
    def european_put(
        spot_price: float,
        strike_price: float,
        risk_free_rate: float,
        volatility: float,
        time_to_maturity: float,
        n_simulations: int = 10000
    ) -> Tuple[float, float]:
        """Price European put option using Monte Carlo."""
        dt = time_to_maturity
        dW = np.random.normal(0, np.sqrt(dt), n_simulations)
        
        S_T = spot_price * np.exp(
            (risk_free_rate - 0.5 * volatility**2) * dt +
            volatility * dW
        )
        
        payoff = np.maximum(strike_price - S_T, 0)
        
        option_price = np.exp(-risk_free_rate * time_to_maturity) * np.mean(payoff)
        std_error = np.std(payoff) / np.sqrt(n_simulations)
        
        return option_price, std_error


class StressTestSimulator:
    """Stress test portfolios under extreme scenarios."""
    
    @staticmethod
    def historical_scenario(
        historical_returns: pd.DataFrame,
        weights: np.ndarray
    ) -> Tuple[Dict, Dict]:
        """
        Stress test using historical scenarios.
        
        Args:
            historical_returns: Historical returns
            weights: Portfolio weights
            
        Returns:
            (worst_scenarios, statistics)
        """
        portfolio_returns = (historical_returns * weights).sum(axis=1)
        
        # Worst days
        worst_returns = portfolio_returns.nsmallest(5)
        
        worst_scenarios = {
            f'worst_day_{i}': ret for i, ret in enumerate(worst_returns.values)
        }
        
        return worst_scenarios, {
            'worst_day': worst_returns.iloc[0],
            'worst_5_avg': worst_returns.mean()
        }
    
    @staticmethod
    def create_shock_scenario(
        asset_prices: pd.Series,
        shock_pct: Dict[str, float]
    ) -> pd.Series:
        """
        Create portfolio under shock scenario.
        
        Example: {'AAPL': -0.20, 'MSFT': -0.15}  # 20%, 15% drops
        
        Args:
            asset_prices: Current asset prices
            shock_pct: Shock percentages per asset
            
        Returns:
            New asset prices
        """
        shocked_prices = asset_prices.copy()
        
        for asset, shock in shock_pct.items():
            if asset in shocked_prices.index:
                shocked_prices[asset] *= (1 + shock)
        
        return shocked_prices


def run_portfolio_simulation_report(
    portfolio_value: float,
    asset_returns: pd.Series,
    asset_volatilities: pd.Series,
    correlations: pd.DataFrame,
    weights: np.ndarray,
    n_simulations: int = 10000
) -> Dict:
    """
    Generate comprehensive Monte Carlo simulation report.
    
    Args:
        portfolio_value: Initial portfolio value
        asset_returns: Expected returns
        asset_volatilities: Volatilities
        correlations: Correlation matrix
        weights: Portfolio weights
        n_simulations: Number of simulations
        
    Returns:
        Complete simulation report
    """
    simulator = MonteCarloSimulator(n_simulations=n_simulations)
    
    # Run simulation
    paths, portfolio_stats = simulator.simulate_portfolio(
        initial_portfolio_value=portfolio_value,
        asset_returns=asset_returns,
        asset_volatilities=asset_volatilities,
        correlations=correlations,
        weights=weights
    )
    
    # Calculate VaR
    var_95 = simulator.calculate_var(paths, confidence_level=0.95, initial_value=portfolio_value)
    var_99 = simulator.calculate_var(paths, confidence_level=0.99, initial_value=portfolio_value)
    
    # Drawdown stats
    dd_stats = simulator.calculate_drawdown_stats(paths)
    
    return {
        'portfolio_stats': portfolio_stats,
        'var_95': var_95,
        'var_99': var_99,
        'drawdown_stats': dd_stats,
        'paths': paths
    }
