"""
Factor Models Module

Implements classical factor models:
- Capital Asset Pricing Model (CAPM)
- Fama-French 3-Factor Model
- Fama-French 5-Factor Model

Calculates:
- Factor exposures
- Factor returns
- Alpha and beta
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from scipy.optimize import minimize
import logging
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CAPM:
    """
    Capital Asset Pricing Model.
    
    Assumes: E(R) = Rf + β(Rm - Rf)
    """
    
    @staticmethod
    def calculate_beta(
        asset_returns: pd.Series,
        market_returns: pd.Series,
        risk_free_rate: float = 0.02
    ) -> Tuple[float, float]:
        """
        Calculate beta from returns.
        
        Args:
            asset_returns: Asset daily returns
            market_returns: Market daily returns
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Tuple of (beta, alpha)
        """
        # Prepare data
        X = add_constant(market_returns.values)
        y = asset_returns.values
        
        # OLS regression
        model = OLS(y, X).fit()
        
        alpha = model.params[0]
        beta = model.params[1]
        
        return beta, alpha
    
    @staticmethod
    def expected_return(
        beta: float,
        market_return: float,
        risk_free_rate: float
    ) -> float:
        """
        Calculate expected return using CAPM.
        
        Args:
            beta: Asset beta
            market_return: Expected market return
            risk_free_rate: Risk-free rate
            
        Returns:
            Expected return
        """
        return risk_free_rate + beta * (market_return - risk_free_rate)


class FamaFrench3Factor:
    """
    Fama-French 3-Factor Model.
    
    Factors:
    1. Market Risk (Rm - Rf) - Market excess return
    2. Size (SMB) - Small Minus Big (small cap premium)
    3. Value (HML) - High Minus Low (value premium)
    
    Model: R = Rf + β_m(Rm-Rf) + β_s*SMB + β_h*HML + ε
    """
    
    @staticmethod
    def estimate_factors(
        returns: pd.DataFrame,  # Asset returns by date
        market_returns: pd.Series,
        size_factor: pd.Series,  # SMB
        value_factor: pd.Series,  # HML
    ) -> Dict:
        """
        Estimate factor loadings.
        
        Args:
            returns: DataFrame of asset returns (columns = assets, index = dates)
            market_returns: Market/portfolio returns
            size_factor: SMB factor returns
            value_factor: HML factor returns
            
        Returns:
            Dictionary with factor loadings and statistics
        """
        results = {}
        
        for ticker in returns.columns:
            asset_ret = returns[ticker]
            
            # Align data
            data = pd.DataFrame({
                'ret': asset_ret,
                'mkt': market_returns,
                'smb': size_factor,
                'hml': value_factor
            }).dropna()
            
            X = add_constant(data[['mkt', 'smb', 'hml']])
            y = data['ret']
            
            model = OLS(y, X).fit()
            
            results[ticker] = {
                'alpha': model.params[0],
                'beta_market': model.params[1],
                'beta_size': model.params[2],
                'beta_value': model.params[3],
                'r_squared': model.rsquared,
                'residual_std': np.sqrt(np.sum(model.resid**2) / (len(data) - 4))
            }
        
        return results
    
    @staticmethod
    def decompose_return(
        total_return: float,
        risk_free_rate: float,
        market_excess_return: float,
        beta_market: float,
        smb_return: float,
        beta_size: float,
        hml_return: float,
        beta_value: float
    ) -> Dict:
        """
        Decompose return attribution.
        
        Args:
            total_return: Total asset return
            risk_free_rate: Risk-free rate
            market_excess_return: Market excess return
            beta_market: Market beta
            smb_return: Size factor return
            beta_size: Size beta
            hml_return: Value factor return
            beta_value: Value beta
            
        Returns:
            Dictionary with return components
        """
        market_contribution = beta_market * market_excess_return
        size_contribution = beta_size * smb_return
        value_contribution = beta_value * hml_return
        alpha = total_return - (risk_free_rate + market_contribution + size_contribution + value_contribution)
        
        return {
            'risk_free_rate': risk_free_rate,
            'market_contribution': market_contribution,
            'size_contribution': size_contribution,
            'value_contribution': value_contribution,
            'alpha': alpha,
            'explained_return': risk_free_rate + market_contribution + size_contribution + value_contribution
        }


class FamaFrench5Factor:
    """
    Fama-French 5-Factor Model.
    
    Extends 3-factor to include:
    4. Profitability (RMW) - Robust Minus Weak
    5. Investment (CMA) - Conservative Minus Aggressive
    """
    
    @staticmethod
    def estimate_factors(
        returns: pd.DataFrame,
        market_returns: pd.Series,
        size_factor: pd.Series,
        value_factor: pd.Series,
        profitability_factor: pd.Series,
        investment_factor: pd.Series
    ) -> Dict:
        """
        Estimate 5-factor loadings.
        
        Args:
            returns: Asset returns
            market_returns: Market returns
            size_factor: SMB
            value_factor: HML
            profitability_factor: RMW
            investment_factor: CMA
            
        Returns:
            Factor loadings dictionary
        """
        results = {}
        
        for ticker in returns.columns:
            asset_ret = returns[ticker]
            
            data = pd.DataFrame({
                'ret': asset_ret,
                'mkt': market_returns,
                'smb': size_factor,
                'hml': value_factor,
                'rmw': profitability_factor,
                'cma': investment_factor
            }).dropna()
            
            X = add_constant(data[['mkt', 'smb', 'hml', 'rmw', 'cma']])
            y = data['ret']
            
            model = OLS(y, X).fit()
            
            results[ticker] = {
                'alpha': model.params[0],
                'beta_market': model.params[1],
                'beta_size': model.params[2],
                'beta_value': model.params[3],
                'beta_profitability': model.params[4],
                'beta_investment': model.params[5],
                'r_squared': model.rsquared,
                'adj_r_squared': model.rsquared_adj,
                'residual_std': np.sqrt(np.sum(model.resid**2) / (len(data) - 6))
            }
        
        return results


class AlphaCalculation:
    """
    Calculate alpha from factor models.
    """
    
    @staticmethod
    def jensen_alpha(
        asset_return: float,
        risk_free_rate: float,
        beta: float,
        market_return: float
    ) -> float:
        """
        Jensen's Alpha (abnormal return).
        
        Args:
            asset_return: Asset period return
            risk_free_rate: Period risk-free rate
            beta: Asset beta to market
            market_return: Market period return
            
        Returns:
            Jensen's alpha
        """
        expected_return = risk_free_rate + beta * (market_return - risk_free_rate)
        alpha = asset_return - expected_return
        return alpha
    
    @staticmethod
    def information_ratio(
        excess_returns: pd.Series,
        benchmark_excess_returns: pd.Series
    ) -> float:
        """
        Information Ratio (alpha per unit of tracking error).
        
        Args:
            excess_returns: Active returns (portfolio - benchmark)
            benchmark_excess_returns: Benchmark excess returns
            
        Returns:
            Information ratio
        """
        active_return = excess_returns.mean() * 252  # Annualized
        tracking_error = excess_returns.std() * np.sqrt(252)
        
        if tracking_error == 0:
            return 0
        
        return active_return / tracking_error


if __name__ == "__main__":
    # Example: Create sample factor data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-01-01', freq='D')
    
    asset_ret = pd.Series(np.random.normal(0.0003, 0.015, len(dates)), index=dates)
    market_ret = pd.Series(np.random.normal(0.0002, 0.01, len(dates)), index=dates)
    
    # Calculate CAPM
    beta, alpha = CAPM.calculate_beta(asset_ret, market_ret)
    print(f"CAPM: Beta = {beta:.3f}, Alpha = {alpha:.6f}")
