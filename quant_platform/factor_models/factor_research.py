"""
Factor Research Pipeline

Analyze factor performance:
- Information Coefficient (correlation with returns)
- Factor decay (relevance over time)
- Factor turnover (stability)
- Factor exposure analysis

Critical for understanding what drives returns.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FactorAnalyzer:
    """Comprehensive factor analysis toolkit."""
    
    @staticmethod
    def information_coefficient(
        factor_values: pd.Series,
        forward_returns: pd.Series,
        method: str = 'spearman'
    ) -> float:
        """
        Calculate Information Coefficient (IC).
        
        IC measures correlation between factor and forward returns.
        - IC > 0.03 is considered good
        - IC > 0.05 is very good
        
        Args:
            factor_values: Factor values
            forward_returns: Forward-looking returns (1-day, 5-day, etc.)
            method: 'pearson' or 'spearman'
            
        Returns:
            Correlation coefficient (IC)
        """
        # Align and remove NaN
        valid_idx = ~(factor_values.isna() | forward_returns.isna())
        f = factor_values[valid_idx]
        r = forward_returns[valid_idx]
        
        if len(f) < 2:
            return 0.0
        
        if method == 'spearman':
            ic, _ = stats.spearmanr(f, r)
        else:  # pearson
            ic, _ = stats.pearsonr(f, r)
        
        return np.nan_to_num(ic)
    
    @staticmethod
    def ic_decay(
        factor_values: pd.DataFrame,
        forward_returns: pd.DataFrame,
        max_periods: int = 20
    ) -> pd.Series:
        """
        Calculate IC decay over time periods.
        
        Shows how relevance of factor decays as
        prediction horizon increases.
        
        Args:
            factor_values: Factor exposure per period
            forward_returns: Returns at different horizons
            max_periods: Maximum periods to analyze
            
        Returns:
            IC values for each period
        """
        ic_values = []
        
        for period in range(1, max_periods + 1):
            if period in forward_returns.columns:
                ic = FactorAnalyzer.information_coefficient(
                    factor_values.iloc[:, 0],  # Use first factor column
                    forward_returns[period]
                )
                ic_values.append(ic)
            else:
                # Calculate IC for this period
                if period <= len(forward_returns):
                    fwd_ret = forward_returns.iloc[:, 0].shift(-period)
                    ic = FactorAnalyzer.information_coefficient(
                        factor_values.iloc[:, 0],
                        fwd_ret
                    )
                    ic_values.append(ic)
        
        return pd.Series(ic_values, index=range(1, len(ic_values) + 1))
    
    @staticmethod
    def factor_turnover(
        factor_values: pd.DataFrame,
        date_column: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Calculate factor turnover.
        
        Measures how much factor rankings change period-to-period.
        Lower is better (more stable).
        
        Turnover = (1/n) * sum|rank_t - rank_t-1| / (n-1)
        Ranges from 0 (no change) to 1 (complete reversal)
        
        Args:
            factor_values: Factor values over time
            date_column: Column containing dates (optional)
            
        Returns:
            Dictionary of turnover metrics
        """
        if date_column and date_column in factor_values.columns:
            grouped = factor_values.groupby(date_column)
            turnovers = []
            
            for date, group in grouped:
                if len(group) > 0:
                    # Rank factor values
                    ranks = group.iloc[:, 0].rank()
                    turnovers.append(ranks)
        else:
            turnovers = [factor_values[col].shift(1) for col in factor_values.columns]
        
        if len(turnovers) < 2:
            return {'turnover': 0.0}
        
        # Calculate rank changes
        rank_changes = []
        for i in range(1, len(turnovers)):
            if isinstance(turnovers[i], pd.Series) and isinstance(turnovers[i-1], pd.Series):
                change = (turnovers[i] - turnovers[i-1]).abs() / len(turnovers[i])
                rank_changes.append(change.mean())
        
        if not rank_changes:
            return {'turnover': 0.0}
        
        avg_turnover = np.mean(rank_changes)
        
        return {
            'turnover': avg_turnover,
            'turnover_std': np.std(rank_changes),
            'turnover_min': np.min(rank_changes),
            'turnover_max': np.max(rank_changes)
        }
    
    @staticmethod
    def ic_zscore(
        ics: pd.Series,
        window: int = 20
    ) -> pd.Series:
        """
        Calculate rolling IC Z-score.
        
        IC Z-score = (IC - rolling_mean(IC)) / rolling_std(IC)
        
        High Z-score = factor is current strong
        Low Z-score = factor is currently weak
        
        Args:
            ics: Time series of IC values
            window: Rolling window size
            
        Returns:
            Z-score time series
        """
        mean = ics.rolling(window=window).mean()
        std = ics.rolling(window=window).std()
        zscore = (ics - mean) / std
        return zscore
    
    @staticmethod
    def factor_contribution_to_returns(
        factor_exposures: pd.DataFrame,
        factor_returns: pd.DataFrame,
        portfolio_returns: pd.Series
    ) -> Dict[str, float]:
        """
        Decompose portfolio return into factor contributions.
        
        Return = sum(exposure_i * factor_return_i) + residual
        
        Args:
            factor_exposures: Factor exposure per holding
            factor_returns: Factor return per period
            portfolio_returns: Actual portfolio returns
            
        Returns:
            Attribution breakdown
        """
        # Factor return contribution
        contribution = {}
        
        for factor in factor_exposures.columns:
            if factor in factor_returns.columns:
                expo = factor_exposures[factor].mean()
                fret = factor_returns[factor].mean()
                contribution[factor] = expo * fret
        
        total_contribution = sum(contribution.values())
        avg_return = portfolio_returns.mean()
        
        contribution['residual'] = avg_return - total_contribution
        contribution['total'] = avg_return
        
        return contribution


class MultiFactorModel:
    """Multi-factor return model."""
    
    def __init__(self, factors: List[str]):
        """
        Initialize multi-factor model.
        
        Args:
            factors: List of factor names
        """
        self.factors = factors
        self.betas = {}
        self.residuals = None
        self.model_r2 = None
        
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Dict:
        """
        Fit multi-factor model: y = alpha + sum(beta_i * X_i) + epsilon
        
        Args:
            X: Factor exposures (n_samples, n_factors)
            y: Target returns
            
        Returns:
            Model coefficients
        """
        # Add intercept
        X_const = np.column_stack([np.ones(len(X)), X.values])
        
        # OLS regression
        try:
            from sklearn.linear_model import LinearRegression
            model = LinearRegression(fit_intercept=False)
            model.fit(X_const, y)
            
            coeffs = model.coef_
            self.betas = {
                'alpha': coeffs[0],
                **{factor: coeffs[i+1] for i, factor in enumerate(self.factors)}
            }
            
            # R-squared
            y_pred = model.predict(X_const)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            self.model_r2 = 1 - (ss_res / ss_tot)
            
            self.residuals = y - y_pred
            
            return {
                'coefficients': self.betas,
                'r_squared': self.model_r2,
                'residual_std': np.std(self.residuals)
            }
            
        except ImportError:
            logger.error("sklearn required for multi-factor model")
            return {}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict returns using fitted model."""
        alpha = self.betas.get('alpha', 0)
        prediction = alpha
        
        for factor in self.factors:
            if factor in self.betas and factor in X.columns:
                prediction += self.betas[factor] * X[factor]
        
        return prediction


def analyze_factor_quality(
    factor_values: pd.DataFrame,
    returns: pd.DataFrame,
    forward_period: int = 1
) -> Dict:
    """
    Comprehensive factor quality analysis.
    
    Args:
        factor_values: Factor exposures over time
        returns: Asset returns
        forward_period: Periods ahead for return forecasting
        
    Returns:
        Comprehensive quality metrics
    """
    analyzer = FactorAnalyzer()
    
    # Calculate forward returns
    forward_returns = returns.shift(-forward_period)
    
    # Get first column for analysis
    if len(factor_values.columns) > 0:
        factor_col = factor_values.iloc[:, 0]
        returns_col = forward_returns.iloc[:, 0] if hasattr(forward_returns, 'iloc') else forward_returns
        
        ic = analyzer.information_coefficient(factor_col, returns_col)
        
        # Decay analysis
        decay = analyzer.ic_decay(factor_values, forward_returns)
        
        # Turnover
        turnover = analyzer.factor_turnover(factor_values)
        
        # IC Z-score
        ics = pd.Series([ic] * len(factor_values))
        z_score = analyzer.ic_zscore(ics)
        
        return {
            'ic': ic,
            'ic_zscore': z_score.mean(),
            'ic_decay': decay.mean(),
            'turnover': turnover['turnover'],
            'predictive_power': 'Strong' if ic > 0.05 else 'Moderate' if ic > 0.03 else 'Weak'
        }
    
    return {}


def factor_regression(
    returns: pd.Series,
    factors: pd.DataFrame
) -> Dict:
    """
    Run Fama-French style factor regression.
    
    Args:
        returns: Portfolio or stock returns
        factors: Factor excess returns (Mkt-RF, SMB, HML, WML, etc.)
        
    Returns:
        Regression results
    """
    try:
        from scipy.stats import linregress
        
        results = {}
        
        for factor in factors.columns:
            factor_vals = factors[factor]
            
            # Remove NaN
            valid_idx = ~(returns.isna() | factor_vals.isna())
            y = returns[valid_idx].values
            x = factor_vals[valid_idx].values
            
            if len(x) > 1:
                slope, intercept, r_value, p_value, std_err = linregress(x, y)
                
                results[factor] = {
                    'beta': slope,
                    'alpha': intercept,
                    'r_squared': r_value ** 2,
                    'p_value': p_value,
                    'std_error': std_err,
                    'significant': p_value < 0.05
                }
        
        return results
        
    except ImportError:
        logger.error("scipy required for factor regression")
        return {}


def create_factor_report(
    factor_values: pd.DataFrame,
    returns: pd.DataFrame,
    factor_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Create comprehensive factor quality report.
    
    Args:
        factor_values: Factor exposures
        returns: Returns data
        factor_names: Human-readable factor names
        
    Returns:
        Report DataFrame
    """
    if factor_names is None:
        factor_names = factor_values.columns.tolist()
    
    report_data = []
    analyzer = FactorAnalyzer()
    
    for i, factor in enumerate(factor_values.columns):
        forward_returns = returns.shift(-1)
        
        ic = analyzer.information_coefficient(
            factor_values[factor],
            forward_returns.iloc[:, 0] if hasattr(forward_returns, 'iloc') else forward_returns
        )
        
        report_data.append({
            'factor': factor_names[i] if i < len(factor_names) else factor,
            'ic': ic,
            'quality': 'Strong' if ic > 0.05 else 'Moderate' if ic > 0.03 else 'Weak',
            'correlation': factor_values[factor].corr(
                forward_returns.iloc[:, 0] if hasattr(forward_returns, 'iloc') else forward_returns
            ),
            'mean': factor_values[factor].mean(),
            'std': factor_values[factor].std()
        })
    
    return pd.DataFrame(report_data)
