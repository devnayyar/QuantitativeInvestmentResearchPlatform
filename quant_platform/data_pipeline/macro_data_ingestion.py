"""
Macroeconomic Data Ingestion Module

Fetches macroeconomic indicators from sources like:
- FRED (Federal Reserve Economic Data)
- Bloomberg
- OECD

Provides economic data for factor analysis and portfolio construction.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import sqlite3
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MacroDataIngestion:
    """
    Fetches and manages macroeconomic indicators.
    
    Supported indicators:
    - Interest rates (Fed Funds, Treasury yields)
    - Inflation (CPI, PPI)
    - Employment (Unemployment rate, NFP)
    - GDP growth
    - VIX volatility index
    """
    
    def __init__(self, db_path: str = "quant_platform.db"):
        """
        Initialize macro data ingestion.
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize database tables for macro data."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS macro_indicators (
                indicator_name TEXT NOT NULL,
                date DATE NOT NULL,
                value REAL,
                frequency TEXT,
                source TEXT,
                PRIMARY KEY (indicator_name, date)
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("Macro data tables initialized")
    
    def add_macro_data(
        self,
        indicator_name: str,
        data: pd.DataFrame,
        frequency: str = 'daily',
        source: str = 'unknown'
    ):
        """
        Add macroeconomic data to database.
        
        Args:
            indicator_name: Name of the indicator (e.g., 'CPI', 'VIX', 'DGS10')
            data: DataFrame with 'date' and 'value' columns
            frequency: 'daily', 'monthly', 'quarterly', 'annual'
            source: Data source identifier
        """
        data = data.copy()
        data['date'] = pd.to_datetime(data['date'])
        data['indicator_name'] = indicator_name
        data['frequency'] = frequency
        data['source'] = source
        
        conn = sqlite3.connect(self.db_path)
        try:
            data[['indicator_name', 'date', 'value', 'frequency', 'source']].to_sql(
                'macro_indicators', conn, if_exists='append', index=False
            )
            conn.commit()
            logger.info(f"Added {len(data)} records for {indicator_name}")
        except sqlite3.IntegrityError:
            logger.warning(f"Some records for {indicator_name} already exist")
        finally:
            conn.close()
    
    def get_macro_data(
        self,
        indicator_name: str,
        start_date: str = None,
        end_date: str = None
    ) -> pd.DataFrame:
        """
        Retrieve macro data from database.
        
        Args:
            indicator_name: Indicator to retrieve
            start_date: Start date filter
            end_date: End date filter
            
        Returns:
            DataFrame with macro data
        """
        conn = sqlite3.connect(self.db_path)
        
        query = "SELECT * FROM macro_indicators WHERE indicator_name = ?"
        params = [indicator_name]
        
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        
        query += " ORDER BY date"
        
        data = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        if len(data) == 0:
            logger.warning(f"No data found for {indicator_name}")
        
        return data
    
    def create_sample_macro_data(self):
        """
        Create sample macroeconomic data for demonstration.
        In production, this would connect to real data sources like FRED API.
        """
        # Clear existing macro data to avoid constraint violations
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM macro_indicators")
        conn.commit()
        conn.close()
        
        dates = pd.date_range('2020-01-01', '2024-01-01', freq='D')
        
        # VIX Index (simulated volatility)
        vix_values = 15 + np.sin(np.arange(len(dates)) / 100) * 10 + np.random.normal(0, 2, len(dates))
        vix_data = pd.DataFrame({'date': dates, 'value': np.maximum(vix_values, 10)})
        self.add_macro_data('VIX', vix_data, frequency='daily', source='CBOE')
        
        # Fed Funds Rate (simulated)
        ffr_values = 2.0 + np.sin(np.arange(len(dates)) / 365) * 1.5
        ffr_data = pd.DataFrame({'date': dates, 'value': ffr_values})
        self.add_macro_data('FEDFUNDS', ffr_data, frequency='daily', source='FED')
        
        # 10-Year Treasury Yield (simulated)
        yield_values = 2.5 + np.sin(np.arange(len(dates)) / 200) * 1.0
        yield_data = pd.DataFrame({'date': dates, 'value': yield_values})
        self.add_macro_data('DGS10', yield_data, frequency='daily', source='FED')
        
        # Inflation Rate (simulated, monthly)
        monthly_dates = pd.date_range('2020-01-01', '2024-01-01', freq='ME')
        inflation_values = 2.0 + np.sin(np.arange(len(monthly_dates)) / 12) * 1.5 + np.random.normal(0, 0.3, len(monthly_dates))
        inflation_data = pd.DataFrame({'date': monthly_dates, 'value': np.maximum(inflation_values, 0)})
        self.add_macro_data('CPIAUCSL', inflation_data, frequency='monthly', source='BLS')
        
        logger.info("Sample macro data created")
    
    def fred_integration_template(self, series_id: str, api_key: str = None):
        """
        Template for FRED (Federal Reserve Economic Data) integration.
        Requires: pip install fredapi
        
        Args:
            series_id: FRED series ID (e.g., 'DGS10' for 10-yr Treasury)
            api_key: FRED API key from https://fred.stlouisfed.org/
            
        Returns:
            DataFrame with FRED data
        """
        logger.info(f"FRED integration template for {series_id}")
        logger.info("To use FRED data, install: pip install pandas-datareader")
        logger.info("Get API key from: https://fred.stlouisfed.org/")
        
        # Example code (requires pandas-datareader):
        # import pandas_datareader as pdr
        # data = pdr.get_data_fred(series_id, start='2020-01-01')
        
        return None


class RiskIndicators:
    """
    Calculate risk indicators from macro data.
    """
    
    @staticmethod
    def calculate_risk_metrics(
        returns: pd.DataFrame,
        window: int = 252  # 1 year in trading days
    ) -> pd.DataFrame:
        """
        Calculate rolling risk metrics.
        
        Args:
            returns: Series of daily returns
            window: Rolling window size
            
        Returns:
            DataFrame with risk metrics
        """
        metrics = pd.DataFrame(index=returns.index)
        
        metrics['volatility'] = returns.rolling(window).std() * np.sqrt(252)
        metrics['skewness'] = returns.rolling(window).skew()
        metrics['kurtosis'] = returns.rolling(window).kurt()
        metrics['var_95'] = returns.rolling(window). \
            quantile(0.05)  # Value at Risk
        
        return metrics
    
    @staticmethod
    def term_structure(tenors: List[str], rates: List[float]) -> Dict:
        """
        Analyze yield curve/term structure.
        
        Args:
            tenors: List of time periods ('1M', '3M', '2Y', '10Y', etc.)
            rates: List of corresponding interest rates
            
        Returns:
            Dictionary with term structure analysis
        """
        analysis = {
            'tenors': tenors,
            'rates': rates,
            'slope_short': rates[-1] - rates[0] if len(rates) > 1 else 0,
            'slope_long': 0,  # 10Y - 2Y
        }
        
        # Calculate curvature
        if len(rates) >= 3:
            mid_idx = len(rates) // 2
            analysis['curvature'] = rates[mid_idx] - (rates[0] + rates[-1]) / 2
        
        return analysis


if __name__ == "__main__":
    macro = MacroDataIngestion()
    macro.create_sample_macro_data()
    
    # Retrieve data
    vix = macro.get_macro_data('VIX')
    print(f"VIX data: {len(vix)} records")
    print(vix.head())
