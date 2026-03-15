"""
Data Cleaning and Validation Module

Handles data quality management including:
- Missing value imputation
- Outlier detection and handling
- Data validation
- Format standardization
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Comprehensive data cleaning for financial time series.
    """
    
    @staticmethod
    def handle_missing_values(
        data: pd.DataFrame,
        method: str = 'forward_fill',
        max_gap: int = 5
    ) -> pd.DataFrame:
        """
        Handle missing values in financial data.
        
        Args:
            data: DataFrame with potential missing values
            method: 'forward_fill', 'interpolate', or 'drop'
            max_gap: Maximum consecutive missing values to fill
            
        Returns:
            DataFrame with missing values handled
        """
        data = data.copy()
        
        if method == 'forward_fill':
            data = data.ffill(limit=max_gap)
            data = data.bfill()
        elif method == 'interpolate':
            data = data.interpolate(method='linear', limit=max_gap)
        elif method == 'drop':
            data = data.dropna()
        
        logger.info(f"Handled missing values using {method}")
        return data
    
    @staticmethod
    def detect_outliers(
        data: pd.Series,
        method: str = 'iqr',
        threshold: float = 3.0
    ) -> Tuple[pd.Series, np.ndarray]:
        """
        Detect outliers in financial data.
        
        Args:
            data: Data series to check
            method: 'iqr' (interquartile range) or 'zscore'
            threshold: Threshold for outlier detection
            
        Returns:
            Cleaned data and boolean mask of outliers
        """
        data = data.copy()
        
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = (data < lower_bound) | (data > upper_bound)
        
        elif method == 'zscore':
            z_scores = np.abs((data - data.mean()) / data.std())
            outliers = z_scores > threshold
        
        else:
            raise ValueError("method must be 'iqr' or 'zscore'")
        
        logger.info(f"Detected {outliers.sum()} outliers")
        return data, outliers
    
    @staticmethod
    def handle_outliers(
        data: pd.Series,
        outlier_mask: np.ndarray,
        method: str = 'clip'
    ) -> pd.Series:
        """
        Handle detected outliers.
        
        Args:
            data: Data with potential outliers
            outlier_mask: Boolean mask of outlier locations
            method: 'clip', 'winsorize', or 'remove'
            
        Returns:
            Data with outliers handled
        """
        data = data.copy()
        
        if method == 'clip':
            lower = data[~outlier_mask].quantile(0.01)
            upper = data[~outlier_mask].quantile(0.99)
            data = data.clip(lower, upper)
        
        elif method == 'winsorize':
            # Winsorization: replace with 5th and 95th percentiles
            lower = data.quantile(0.05)
            upper = data.quantile(0.95)
            data = np.where(data < lower, lower,
                          np.where(data > upper, upper, data))
        
        elif method == 'remove':
            data = data[~outlier_mask]
        
        logger.info(f"Handled outliers using {method}")
        return data
    
    @staticmethod
    def validate_price_data(data: pd.DataFrame) -> Dict[str, any]:
        """
        Validate OHLCV price data integrity.
        
        Args:
            data: Price data with open, high, low, close, volume
            
        Returns:
            Dictionary with validation results
        """
        results = {
            'valid': True,
            'issues': []
        }
        
        # Check OHLC relationships
        if all(col in data.columns for col in ['open', 'high', 'low', 'close']):
            inv_high = (data['high'] < data['close']) | (data['high'] < data['open']) | (data['high'] < data['low'])
            inv_low = (data['low'] > data['close']) | (data['low'] > data['open']) | (data['low'] > data['high'])
            
            if inv_high.sum() > 0:
                results['valid'] = False
                results['issues'].append(f"Invalid high prices: {inv_high.sum()} records")
            
            if inv_low.sum() > 0:
                results['valid'] = False
                results['issues'].append(f"Invalid low prices: {inv_low.sum()} records")
        
        # Check for negative prices
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in data.columns and (data[col] < 0).sum() > 0:
                results['valid'] = False
                results['issues'].append(f"Negative prices in {col}")
        
        # Check volume
        if 'volume' in data.columns and (data['volume'] < 0).sum() > 0:
            results['valid'] = False
            results['issues'].append("Negative volume detected")
        
        logger.info(f"Data validation: {'PASSED' if results['valid'] else 'FAILED'}")
        if results['issues']:
            for issue in results['issues']:
                logger.warning(f"  - {issue}")
        
        return results
    
    @staticmethod
    def normalize_data(
        data: pd.DataFrame,
        method: str = 'standard',
        exclude_cols: List[str] = None
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Normalize numerical data for ML models.
        
        Args:
            data: DataFrame to normalize
            method: 'standard' (z-score) or 'minmax'
            exclude_cols: Columns to exclude from normalization
            
        Returns:
            Normalized data and scaling parameters
        """
        data = data.copy()
        exclude_cols = exclude_cols or []
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        scaling_params = {}
        
        if method == 'standard':
            for col in numeric_cols:
                mean = data[col].mean()
                std = data[col].std()
                data[col] = (data[col] - mean) / (std + 1e-8)
                scaling_params[col] = {'mean': mean, 'std': std}
        
        elif method == 'minmax':
            for col in numeric_cols:
                min_val = data[col].min()
                max_val = data[col].max()
                data[col] = (data[col] - min_val) / (max_val - min_val + 1e-8)
                scaling_params[col] = {'min': min_val, 'max': max_val}
        
        logger.info(f"Data normalized using {method}")
        return data, scaling_params


class DataQualityMonitor:
    """
    Monitor data quality and report issues.
    """
    
    @staticmethod
    def generate_quality_report(data: pd.DataFrame) -> Dict:
        """
        Generate comprehensive data quality report.
        
        Args:
            data: DataFrame to analyze
            
        Returns:
            Dictionary with quality metrics
        """
        report = {
            'total_records': len(data),
            'total_columns': len(data.columns),
            'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024 / 1024,
            'missing_values': data.isnull().sum().to_dict(),
            'missing_values_pct': (data.isnull().sum() / len(data) * 100).to_dict(),
            'data_types': data.dtypes.to_dict(),
            'numeric_summary': data.describe().to_dict(),
        }
        
        return report
    
    @staticmethod
    def print_quality_report(report: Dict):
        """Pretty print data quality report."""
        print("\n" + "="*60)
        print("DATA QUALITY REPORT")
        print("="*60)
        print(f"Total Records: {report['total_records']}")
        print(f"Total Columns: {report['total_columns']}")
        print(f"Memory Usage: {report['memory_usage_mb']:.2f} MB")
        
        print("\nMissing Values:")
        for col, count in report['missing_values'].items():
            if count > 0:
                pct = report['missing_values_pct'][col]
                print(f"  {col}: {count} ({pct:.2f}%)")
        
        print("\n" + "="*60)


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100)
    sample_data = pd.DataFrame({
        'date': dates,
        'close': 100 + np.cumsum(np.random.normal(0, 2, 100)),
        'volume': np.random.randint(1000000, 10000000, 100)
    })
    
    cleaner = DataCleaner()
    
    # Validate
    validation = cleaner.validate_price_data(sample_data)
    print(f"Validation: {validation}")
    
    # Generate quality report
    monitor = DataQualityMonitor()
    report = monitor.generate_quality_report(sample_data)
    monitor.print_quality_report(report)
