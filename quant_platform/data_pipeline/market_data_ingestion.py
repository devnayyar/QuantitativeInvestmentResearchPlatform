"""
Market Data Ingestion Module

Fetches stock and ETF prices from various sources including Yahoo Finance,
Alpha Vantage, and other financial data providers.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
import sqlite3
from pathlib import Path
import logging
from typing import List, Dict, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MarketDataIngestion:
    """
    Handles ingestion of market data from multiple sources.
    
    Supports:
    - Stock prices (OHLCV)
    - ETF prices
    - Index data
    - Options data (future)
    
    The data is cleaned and stored in SQLite or parquet format.
    """
    
    def __init__(self, db_path: str = "quant_platform.db"):
        """
        Initialize the Market Data Ingestion system.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize SQLite database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create price table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS price_history (
                ticker TEXT NOT NULL,
                date DATE NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                adj_close REAL,
                volume INTEGER,
                PRIMARY KEY (ticker, date)
            )
        ''')
        
        # Create metadata table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS asset_metadata (
                ticker TEXT PRIMARY KEY,
                name TEXT,
                asset_type TEXT,
                sector TEXT,
                industry TEXT,
                last_updated TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")
    
    def fetch_stock_data(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str = None,
        progress: bool = True
    ) -> pd.DataFrame:
        """
        Fetch historical stock data using Yahoo Finance.
        
        Args:
            tickers: List of stock ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format (default: today)
            progress: Show progress bar
            
        Returns:
            DataFrame with multi-index (ticker, date)
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        logger.info(f"Fetching data for {len(tickers)} tickers from {start_date} to {end_date}")
        
        try:
            data = yf.download(
                tickers,
                start=start_date,
                end=end_date,
                progress=progress
            )
            
            # Handle single ticker case (returns Series instead of DataFrame)
            if len(tickers) == 1:
                data.index.name = 'date'
                data['ticker'] = tickers[0]
                data = data.reset_index()
            else:
                # For multiple tickers: stack to long format
                data = data.stack()
                data.index.names = ['date', 'ticker']
                data = data.reset_index()
            
            # Standardize column names to lowercase
            data.columns = [col.lower() for col in data.columns]
            
            # Rename 'adj close' to 'adj_close' for consistency
            if 'adj close' in data.columns:
                data.rename(columns={'adj close': 'adj_close'}, inplace=True)
            
            # Keep only the OHLCV columns we need
            cols_to_keep = ['date', 'ticker', 'open', 'high', 'low', 'close', 'adj_close', 'volume']
            cols_available = [col for col in cols_to_keep if col in data.columns]
            data = data[cols_available]
            
            logger.info(f"Successfully fetched {len(data)} records")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching stock data: {e}")
            raise
    
    def save_to_database(self, data: pd.DataFrame):
        """
        Save price data to SQLite database.
        
        Args:
            data: DataFrame with columns: ticker, date, open, high, low, close, adj_close, volume
        """
        conn = sqlite3.connect(self.db_path)
        
        # Rename columns to match database schema
        data_copy = data.copy()
        data_copy.columns = [col.lower().replace(' ', '') for col in data_copy.columns]
        
        try:
            data_copy.to_sql('price_history', conn, if_exists='append', index=False)
            conn.commit()
            logger.info(f"Saved {len(data_copy)} records to database")
        except sqlite3.IntegrityError:
            logger.warning("Some records already exist in database, skipping duplicates")
        finally:
            conn.close()
    
    def get_data_from_db(
        self,
        ticker: str,
        start_date: str = None,
        end_date: str = None
    ) -> pd.DataFrame:
        """
        Retrieve price data from database.
        
        Args:
            ticker: Stock ticker symbol
            start_date: Start date filter (optional)
            end_date: End date filter (optional)
            
        Returns:
            DataFrame with price history
        """
        conn = sqlite3.connect(self.db_path)
        
        query = "SELECT * FROM price_history WHERE ticker = ?"
        params = [ticker]
        
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        
        query += " ORDER BY date"
        
        data = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        data['date'] = pd.to_datetime(data['date'])
        return data
    
    def cleanup_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate market data.
        
        Handles:
        - Forward fill for missing values
        - Remove duplicates
        - Validate OHLC relationships (Low <= Close <= High, etc.)
        
        Args:
            data: Raw price data
            
        Returns:
            Cleaned data
        """
        data = data.copy()
        
        # Sort by date
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values('date')
        
        # Forward fill missing values (max 5 days)
        numeric_cols = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
        for col in numeric_cols:
            if col in data.columns:
                data[col] = data[col].ffill(limit=5)
        
        # Remove rows with all NaN prices
        data = data.dropna(subset=['close'])
        
        # Remove duplicates
        data = data.drop_duplicates(subset=['ticker', 'date'], keep='first')
        
        # Validate OHLC relationships
        if all(col in data.columns for col in ['open', 'high', 'low', 'close']):
            mask = (data['high'] >= data['close']) & \
                   (data['high'] >= data['open']) & \
                   (data['low'] <= data['close']) & \
                   (data['low'] <= data['open'])
            invalid_count = (~mask).sum()
            if invalid_count > 0:
                logger.warning(f"Found {invalid_count} invalid OHLC records")
                # Adjust invalid records
                data.loc[~mask, 'high'] = data.loc[~mask, [
                    'open', 'close', 'high'
                ]].max(axis=1)
                data.loc[~mask, 'low'] = data.loc[~mask, [
                    'open', 'close', 'low'
                ]].min(axis=1)
        
        logger.info(f"Data cleanup complete: {len(data)} records retained")
        return data
    
    def compute_returns(self, data: pd.DataFrame, method: str = 'log') -> pd.DataFrame:
        """
        Compute daily returns from price data.
        
        Args:
            data: Price data with 'date' and 'close' columns
            method: 'simple' or 'log' returns
            
        Returns:
            DataFrame with returns column
        """
        data = data.copy()
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values('date')
        
        if method == 'simple':
            data['returns'] = data['close'].pct_change()
        elif method == 'log':
            data['returns'] = np.log(data['close'] / data['close'].shift(1))
        else:
            raise ValueError("method must be 'simple' or 'log'")
        
        return data


class EtfDataIngestion(MarketDataIngestion):
    """
    Specialized class for ETF data ingestion.
    Inherits from MarketDataIngestion with ETF-specific methods.
    """
    
    def fetch_etf_data(
        self,
        etf_tickers: List[str],
        start_date: str,
        end_date: str = None,
        progress: bool = True
    ) -> pd.DataFrame:
        """
        Fetch ETF data (uses same method as stocks but for ETF tickers).
        
        Args:
            etf_tickers: List of ETF ticker symbols
            start_date: Start date
            end_date: End date
            progress: Show progress
            
        Returns:
            DataFrame with ETF price data
        """
        return self.fetch_stock_data(etf_tickers, start_date, end_date, progress)
    
    def get_etf_holdings(self, etf_ticker: str) -> Dict:
        """
        Get ETF holdings information.
        Note: This is a placeholder for external data source integration.
        
        Args:
            etf_ticker: ETF ticker symbol
            
        Returns:
            Dictionary with holdings info
        """
        logger.info(f"Note: ETF holdings require manual data integration from yfinance/Yahoo Finance")
        
        try:
            etf = yf.Ticker(etf_ticker)
            info = {
                'ticker': etf_ticker,
                'name': etf.info.get('longName', 'N/A'),
                'expense_ratio': etf.info.get('expenseRatio', None),
                'nav': etf.info.get('navPrice', None),
            }
            return info
        except Exception as e:
            logger.warning(f"Could not fetch ETF info for {etf_ticker}: {e}")
            return {}


# Example usage
if __name__ == "__main__":
    ingestion = MarketDataIngestion()
    
    # Fetch sample data
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    start_date = '2023-01-01'
    end_date = '2024-01-01'
    
    # Fetch data
    data = ingestion.fetch_stock_data(tickers, start_date, end_date)
    
    # Clean data
    data_clean = ingestion.cleanup_data(data)
    
    # Save to database
    ingestion.save_to_database(data_clean)
    
    # Retrieve and compute returns
    aapl_data = ingestion.get_data_from_db('AAPL')
    aapl_returns = ingestion.compute_returns(aapl_data)
    print(aapl_returns.head())
