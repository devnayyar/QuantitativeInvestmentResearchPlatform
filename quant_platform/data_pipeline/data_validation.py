"""
Data Validation & Statistical Tests

Critical tests for ML/quant models:
- Kolmogorov-Smirnov (KS) test
- Population Stability Index (PSI)
- Augmented Dickey-Fuller (ADF) for stationarity
- Normal distribution tests
- Autocorrelation tests
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataValidator:
    """Comprehensive data validation toolkit."""
    
    @staticmethod
    def kolmogorov_smirnov_test(
        data1: pd.Series,
        data2: pd.Series,
        alpha: float = 0.05
    ) -> Dict:
        """
        Kolmogorov-Smirnov Test
        
        Tests if two distributions are the same.
        Used to detect data drift between training and test data.
        
        H0: Distributions are the same
        Reject H0 if p-value < alpha
        
        Args:
            data1: First sample
            data2: Second sample
            alpha: Significance level
            
        Returns:
            Test results dictionary
        """
        # Remove NaN
        d1 = data1.dropna()
        d2 = data2.dropna()
        
        if len(d1) < 2 or len(d2) < 2:
            return {'statistic': 0, 'p_value': 1.0, 'reject_h0': False}
        
        statistic, p_value = stats.ks_2samp(d1, d2)
        
        return {
            'statistic': statistic,
            'p_value': p_value,
            'reject_h0': p_value < alpha,
            'interpretation': 'Data distributions differ' if p_value < alpha else 'Data distributions similar'
        }
    
    @staticmethod
    def population_stability_index(
        expected: pd.Series,
        actual: pd.Series,
        bins: int = 10
    ) -> Dict:
        """
        Population Stability Index (PSI)
        
        Measures how much a variable has shifted between two samples.
        Common thresholds:
        - PSI < 0.1: Negligible shift
        - 0.1 <= PSI < 0.25: Small shift
        - PSI >= 0.25: Large shift (investigate)
        
        Args:
            expected: Expected distribution (training data)
            actual: Actual distribution (test data)
            bins: Number of bins for distribution
            
        Returns:
            PSI analysis dictionary
        """
        # Remove NaN and infinities
        expected = expected.replace([np.inf, -np.inf], np.nan).dropna()
        actual = actual.replace([np.inf, -np.inf], np.nan).dropna()
        
        if len(expected) < 2 or len(actual) < 2:
            return {'psi': 0, 'shift_magnitude': 'None'}
        
        # Create bins based on expected distribution
        expected_val, bin_edges = np.histogram(expected, bins=bins)
        actual_val, _ = np.histogram(actual, bins=bin_edges)
        
        # Add small constant to avoid log(0)
        expected_pct = (expected_val + 0.0001) / expected_val.sum()
        actual_pct = (actual_val + 0.0001) / actual_val.sum()
        
        # PSI calculation
        psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
        
        # Magnitude classification
        if psi < 0.1:
            magnitude = 'Negligible'
        elif psi < 0.25:
            magnitude = 'Small'
        else:
            magnitude = 'Large'
        
        return {
            'psi': psi,
            'shift_magnitude': magnitude,
            'expected_mean': expected.mean(),
            'actual_mean': actual.mean(),
            'expected_std': expected.std(),
            'actual_std': actual.std()
        }
    
    @staticmethod
    def augmented_dickey_fuller_test(
        timeseries: pd.Series,
        alpha: float = 0.05
    ) -> Dict:
        """
        Augmented Dickey-Fuller Test
        
        Tests for unit root (stationarity).
        H0: Time series has a unit root (non-stationary)
        Reject H0 if p-value < alpha mean series IS stationary
        
        Important: Most financial time series are non-stationary!
        Use differencing to make stationary.
        
        Args:
            timeseries: Time series data
            alpha: Significance level
            
        Returns:
            ADF test results
        """
        try:
            from statsmodels.tsa.stattools import adfuller
            
            ts = timeseries.dropna()
            
            if len(ts) < 4:
                return {
                    'adf_statistic': 0,
                    'p_value': 1.0,
                    'is_stationary': False,
                    'num_lags': 0
                }
            
            result = adfuller(ts, autolag='AIC')
            
            is_stationary = result[1] < alpha
            
            return {
                'adf_statistic': result[0],
                'p_value': result[1],
                'critical_values': result[4],
                'num_lags': result[2],
                'is_stationary': is_stationary,
                'interpretation': 'Stationary' if is_stationary else 'Non-stationary'
            }
        except ImportError:
            logger.error("statsmodels required for ADF test")
            return {}
    
    @staticmethod
    def normality_test(
        data: pd.Series,
        alpha: float = 0.05
    ) -> Dict:
        """
        Test for normality using Shapiro-Wilk test.
        
        H0: Data is normally distributed
        Reject H0 if p-value < alpha
        
        Args:
            data: Data to test
            alpha: Significance level
            
        Returns:
            Normality test results
        """
        clean_data = data.dropna()
        
        if len(clean_data) < 3:
            return {'is_normal': False, 'p_value': 1.0}
        
        if len(clean_data) > 5000:
            # Shapiro-Wilk can be slow for large samples
            # Use Anderson-Darling instead
            statistic, p_value = stats.anderson(clean_data)[:2]
        else:
            statistic, p_value = stats.shapiro(clean_data)
        
        is_normal = p_value >= alpha
        
        # Skewness and kurtosis
        skewness = stats.skew(clean_data)
        kurtosis = stats.kurtosis(clean_data)
        
        return {
            'is_normal': is_normal,
            'p_value': p_value,
            'statistic': statistic,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'interpretation': 'Normal' if is_normal else 'Non-normal'
        }
    
    @staticmethod
    def autocorrelation_test(
        timeseries: pd.Series,
        max_lag: int = 20
    ) -> Dict:
        """
        Test for autocorrelation using Ljung-Box test.
        
        H0: No autocorrelation
        
        Args:
            timeseries: Time series data
            max_lag: Maximum lag to test
            
        Returns:
            Autocorrelation analysis
        """
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            
            ts = timeseries.dropna()
            
            if len(ts) < max_lag + 2:
                return {'autocorrelated': False, 'p_values': []}
            
            # Ljung-Box test
            lb_result = acorr_ljungbox(ts, lags=min(max_lag, len(ts)//2), return_df=False)
            
            # Check if any lag is significant
            p_values = lb_result[1]
            autocorrelated = (p_values < 0.05).any()
            
            return {
                'autocorrelated': autocorrelated,
                'p_values': p_values,
                'max_p_value': p_values.max(),
                'significant_lags': np.where(p_values < 0.05)[0].tolist()
            }
            
        except ImportError:
            logger.error("statsmodels required for autocorrelation test")
            return {}
    
    @staticmethod
    def missing_value_analysis(
        data: pd.DataFrame
    ) -> Dict:
        """
        Analyze missing values in dataset.
        
        Args:
            data: Input data
            
        Returns:
            Missing value statistics
        """
        analysis = {}
        
        for col in data.columns:
            missing_count = data[col].isna().sum()
            missing_pct = missing_count / len(data) * 100
            
            analysis[col] = {
                'missing_count': missing_count,
                'missing_pct': missing_pct,
                'complete': missing_count == 0
            }
        
        return analysis
    
    @staticmethod
    def outlier_detection(
        data: pd.Series,
        method: str = 'iqr',
        threshold: float = 3.0
    ) -> Dict:
        """
        Detect outliers using IQR or Z-score.
        
        Args:
            data: Data to analyze
            method: 'iqr' or 'zscore'
            threshold: Threshold for outlier classification
            
        Returns:
            Outlier detection results
        """
        clean_data = data.dropna()
        
        if method == 'iqr':
            Q1 = clean_data.quantile(0.25)
            Q3 = clean_data.quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (clean_data < lower_bound) | (clean_data > upper_bound)
            
        else:  # zscore
            z_scores = np.abs(stats.zscore(clean_data))
            outliers = z_scores > threshold
        
        return {
            'num_outliers': outliers.sum(),
            'pct_outliers': outliers.sum() / len(clean_data) * 100,
            'outlier_indices': np.where(outliers)[0].tolist(),
            'clean_data_size': len(clean_data) - outliers.sum()
        }


class FeatureValidator:
    """Validate features for ML models."""
    
    @staticmethod
    def check_feature_drift(
        train_features: pd.DataFrame,
        test_features: pd.DataFrame,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Check for data drift in each feature.
        
        Args:
            train_features: Training set features
            test_features: Test set features
            alpha: Significance level
            
        Returns:
            DataFrame with drift analysis for each feature
        """
        validator = DataValidator()
        results = []
        
        for col in train_features.columns:
            if col in test_features.columns:
                ks_result = validator.kolmogorov_smirnov_test(
                    train_features[col],
                    test_features[col],
                    alpha=alpha
                )
                
                psi_result = validator.population_stability_index(
                    train_features[col],
                    test_features[col]
                )
                
                results.append({
                    'feature': col,
                    'ks_statistic': ks_result['statistic'],
                    'ks_p_value': ks_result['p_value'],
                    'ks_drift_detected': ks_result['reject_h0'],
                    'psi': psi_result['psi'],
                    'psi_magnitude': psi_result['shift_magnitude']
                })
        
        return pd.DataFrame(results)
    
    @staticmethod
    def correlation_stability(
        train_features: pd.DataFrame,
        test_features: pd.DataFrame,
        target: Optional[pd.Series] = None,
        test_target: Optional[pd.Series] = None
    ) -> Dict:
        """
        Check if feature correlations have shifted.
        
        Args:
            train_features: Training features
            test_features: Test features
            target: Training target (optional)
            test_target: Test target (optional)
            
        Returns:
            Correlation stability analysis
        """
        train_corr = train_features.corr()
        test_corr = test_features.corr()
        
        # Correlation change
        corr_diff = (test_corr - train_corr).abs().max().max()
        
        results = {
            'max_correlation_change': corr_diff,
            'correlation_stable': corr_diff < 0.1
        }
        
        # Target correlation stability
        if target is not None and test_target is not None:
            train_target_corr = train_features.corrwith(target)
            test_target_corr = test_features.corrwith(test_target)
            
            target_corr_change = (test_target_corr - train_target_corr).abs().max()
            results['max_target_correlation_change'] = target_corr_change
        
        return results


def comprehensive_data_report(
    data: pd.DataFrame,
    target: Optional[pd.Series] = None
) -> Dict:
    """
    Generate comprehensive data quality report.
    
    Args:
        data: Input DataFrame
        target: Optional target variable
        
    Returns:
        Comprehensive data analysis
    """
    validator = DataValidator()
    report = {
        'missing_values': validator.missing_value_analysis(data),
        'features': {}
    }
    
    for col in data.select_dtypes(include=[np.number]).columns:
        col_data = data[col]
        
        report['features'][col] = {
            'dtype': str(col_data.dtype),
            'non_null_count': col_data.notna().sum(),
            'null_count': col_data.isna().sum(),
            'mean': col_data.mean(),
            'std': col_data.std(),
            'min': col_data.min(),
            'max': col_data.max(),
            'normality': validator.normality_test(col_data),
            'outliers': validator.outlier_detection(col_data)
        }
        
        # Include ADF test for time series
        if 'date' in data.columns:
            report['features'][col]['adf_test'] = validator.augmented_dickey_fuller_test(col_data)
    
    return report
