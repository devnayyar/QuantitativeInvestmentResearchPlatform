"""
Walk-Forward Validation

Critical for ML in finance:
- Rolling training windows
- Out-of-sample testing
- Parameter optimization stability
- Prevents look-ahead bias

This prevents overfitting and gives realistic performance estimates.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Callable, Optional
from dataclasses import dataclass
import logging
from sklearn.model_selection import TimeSeriesSplit

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WalkForwardWindow:
    """Single walk-forward window."""
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_data: pd.DataFrame
    test_data: pd.DataFrame
    window_id: int


class WalkForwardValidator:
    """
    Walk-forward validation framework.
    
    Typical setup:
    - Training: 252 days (1 year)
    - Testing: 63 days (1 quarter)
    - Step: 21 days (1 month)
    
    This prevents look-ahead bias while ensuring
    out-of-sample evaluation.
    """
    
    def __init__(
        self,
        train_period_days: int = 252,
        test_period_days: int = 63,
        step_size_days: int = 21,
        min_train_size: int = 100
    ):
        """
        Initialize walk-forward validator.
        
        Args:
            train_period_days: Days in training window
            test_period_days: Days in testing (OOS) window
            step_size_days: Days to advance each iteration
            min_train_size: Minimum training samples required
        """
        self.train_period_days = train_period_days
        self.test_period_days = test_period_days
        self.step_size_days = step_size_days
        self.min_train_size = min_train_size
        self.windows: List[WalkForwardWindow] = []
        
    def create_windows(self, data: pd.DataFrame) -> List[WalkForwardWindow]:
        """
        Create walk-forward windows.
        
        Args:
            data: Time series data with 'date' column
            
        Returns:
            List of WalkForwardWindow objects
        """
        dates = sorted(data['date'].unique())
        
        if len(dates) < self.train_period_days + self.test_period_days:
            logger.warning(
                f"Insufficient data ({len(dates)} days) for walk-forward validation"
            )
            return []
        
        windows = []
        window_id = 0
        
        idx = 0
        while idx + self.train_period_days + self.test_period_days < len(dates):
            # Training period
            train_start_idx = idx
            train_end_idx = idx + self.train_period_days
            
            # Testing period
            test_start_idx = train_end_idx
            test_end_idx = test_start_idx + self.test_period_days
            
            # Extract windows
            train_dates = dates[train_start_idx:train_end_idx]
            test_dates = dates[test_start_idx:test_end_idx]
            
            if len(train_dates) < self.min_train_size:
                break
            
            train_data = data[data['date'].isin(train_dates)].copy()
            test_data = data[data['date'].isin(test_dates)].copy()
            
            window = WalkForwardWindow(
                train_start=pd.Timestamp(train_dates[0]),
                train_end=pd.Timestamp(train_dates[-1]),
                test_start=pd.Timestamp(test_dates[0]),
                test_end=pd.Timestamp(test_dates[-1]),
                train_data=train_data,
                test_data=test_data,
                window_id=window_id
            )
            
            windows.append(window)
            window_id += 1
            
            # Advance to next window
            idx += self.step_size_days
        
        self.windows = windows
        logger.info(f"Created {len(windows)} walk-forward windows")
        return windows
    
    def backtest_window(
        self,
        window: WalkForwardWindow,
        train_fn: Callable,
        predict_fn: Callable,
        metric_fn: Callable
    ) -> Dict:
        """
        Backtest single walk-forward window.
        
        Args:
            window: WalkForwardWindow
            train_fn: Function to train on window.train_data
            predict_fn: Function to generate predictions on window.test_data
            metric_fn: Function to compute metrics
            
        Returns:
            Dictionary of metrics
        """
        logger.info(
            f"Window {window.window_id}: "
            f"Train ({window.train_start.date()}-{window.train_end.date()}) "
            f"Test ({window.test_start.date()}-{window.test_end.date()})"
        )
        
        # Train on training data
        model = train_fn(window.train_data)
        
        # Predict on test data
        predictions = predict_fn(model, window.test_data)
        
        # Evaluate
        metrics = metric_fn(window.test_data, predictions)
        metrics['window_id'] = window.window_id
        metrics['train_period'] = (window.train_end - window.train_start).days
        metrics['test_period'] = (window.test_end - window.test_start).days
        
        return metrics
    
    def run_backtest(
        self,
        data: pd.DataFrame,
        train_fn: Callable,
        predict_fn: Callable,
        metric_fn: Callable
    ) -> pd.DataFrame:
        """
        Run complete walk-forward backtest.
        
        Args:
            data: Time series data
            train_fn: Training function
            predict_fn: Prediction function
            metric_fn: Metric calculation function
            
        Returns:
            DataFrame with results for each window
        """
        windows = self.create_windows(data)
        
        if not windows:
            logger.error("No valid windows created")
            return pd.DataFrame()
        
        results = []
        
        for window in windows:
            try:
                metrics = self.backtest_window(
                    window, train_fn, predict_fn, metric_fn
                )
                results.append(metrics)
            except Exception as e:
                logger.error(f"Error in window {window.window_id}: {e}")
                continue
        
        results_df = pd.DataFrame(results)
        
        # Summary statistics
        if not results_df.empty:
            logger.info("\n=== Walk-Forward Summary ===")
            for col in results_df.select_dtypes(include=[np.number]).columns:
                if col not in ['window_id', 'train_period', 'test_period']:
                    mean_val = results_df[col].mean()
                    std_val = results_df[col].std()
                    logger.info(f"{col}: {mean_val:.4f} ± {std_val:.4f}")
        
        return results_df


class AnchoredWalkForward:
    """
    Anchored walk-forward validation.
    
    Uses expanding training window:
    - Training: grows from start
    - Testing: fixed size rolling window
    
    Better for latest data importance.
    """
    
    def __init__(
        self,
        initial_train_period: int = 252,
        test_period_days: int = 63,
        step_size_days: int = 21
    ):
        self.initial_train_period = initial_train_period
        self.test_period_days = test_period_days
        self.step_size_days = step_size_days
        self.windows: List[WalkForwardWindow] = []
        
    def create_windows(self, data: pd.DataFrame) -> List[WalkForwardWindow]:
        """Create anchored walk-forward windows."""
        dates = sorted(data['date'].unique())
        
        windows = []
        window_id = 0
        
        train_start_idx = 0
        train_end_idx = self.initial_train_period
        
        while train_end_idx + self.test_period_days < len(dates):
            # Training data expands from beginning
            train_dates = dates[train_start_idx:train_end_idx]
            
            # Test data moves forward
            test_start_idx = train_end_idx
            test_end_idx = test_start_idx + self.test_period_days
            test_dates = dates[test_start_idx:test_end_idx]
            
            train_data = data[data['date'].isin(train_dates)].copy()
            test_data = data[data['date'].isin(test_dates)].copy()
            
            window = WalkForwardWindow(
                train_start=pd.Timestamp(train_dates[0]),
                train_end=pd.Timestamp(train_dates[-1]),
                test_start=pd.Timestamp(test_dates[0]),
                test_end=pd.Timestamp(test_dates[-1]),
                train_data=train_data,
                test_data=test_data,
                window_id=window_id
            )
            
            windows.append(window)
            window_id += 1
            
            # Advance test window
            train_end_idx += self.step_size_days
        
        self.windows = windows
        logger.info(f"Created {len(windows)} anchored walk-forward windows")
        return windows


def compare_backtest_stability(
    results_df: pd.DataFrame,
    metric_cols: Optional[List[str]] = None
) -> Dict:
    """
    Analyze backtest result stability across walk-forward windows.
    
    Args:
        results_df: Results from walk-forward backtest
        metric_cols: Columns to analyze (default: all numeric)
        
    Returns:
        Stability analysis dictionary
    """
    if results_df.empty:
        return {}
    
    if metric_cols is None:
        metric_cols = results_df.select_dtypes(include=[np.number]).columns.tolist()
        metric_cols = [c for c in metric_cols if c not in ['window_id']]
    
    stability = {}
    
    for col in metric_cols:
        if col in results_df.columns:
            values = results_df[col].dropna()
            
            stability[col] = {
                'mean': values.mean(),
                'std': values.std(),
                'cv': values.std() / abs(values.mean()) if values.mean() != 0 else np.inf,
                'min': values.min(),
                'max': values.max(),
                'range': values.max() - values.min(),
                'sharpe_consistency': (values > 0).sum() / len(values)  # % positive
            }
    
    return stability


def plot_walkforward_results(
    results_df: pd.DataFrame,
    metric: str = 'sharpe_ratio',
    title: str = 'Walk-Forward Results'
):
    """
    Plot walk-forward backtest results.
    
    Args:
        results_df: Results DataFrame
        metric: Metric to plot
        title: Chart title
    """
    try:
        import matplotlib.pyplot as plt
        
        if metric not in results_df.columns:
            logger.error(f"Metric '{metric}' not found in results")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(
            results_df['window_id'],
            results_df[metric],
            marker='o',
            linestyle='-',
            linewidth=2,
            markersize=8
        )
        ax.axhline(y=results_df[metric].mean(), color='r', linestyle='--', label='Mean')
        ax.fill_between(
            results_df['window_id'],
            results_df[metric] - results_df[metric].std(),
            results_df[metric] + results_df[metric].std(),
            alpha=0.2
        )
        
        ax.set_xlabel('Window ID')
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
        
    except ImportError:
        logger.warning("Matplotlib not available for plotting")
        return None
