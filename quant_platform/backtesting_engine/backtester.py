"""
Backtesting Engine Module

Simulates strategy performance with realistic assumptions:
- Transaction costs
- Slippage
- Position sizing
- Rebalancing

Calculates comprehensive performance metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Backtester:
    """
    Backtesting engine for strategy evaluation.
    """
    
    def __init__(self,
                 initial_capital: float = 100000,
                 commission: float = 0.001,  # 0.1% per trade
                 slippage: float = 0.0005):  # 0.05%
        """
        Initialize backtester.
        
        Args:
            initial_capital: Starting capital
            commission: Trading commission (% per trade)
            slippage: Slippage cost (% per trade)
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        
        self.portfolio_value = []
        self.positions = {}
        self.trades = []
        self.metrics = {}
    
    def backtest(self,
                 data: pd.DataFrame,
                 signals: pd.DataFrame,
                 position_size: float = 0.95) -> Dict:
        """
        Run backtest on strategy signals.
        
        Args:
            data: OHLCV data
            signals: Trading signals (1=long, -1=short, 0=neutral)
            position_size: Fraction of capital to risk per trade
            
        Returns:
            Dictionary with backtest results
        """
        cash = self.initial_capital
        position_qty = 0
        portfolio_values = [self.initial_capital]
        
        # Combine data and signals
        combined = pd.concat([data, signals], axis=1)
        
        for idx, row in combined.iterrows():
            signal = row['signal']
            close_price = row['close']
            
            # Execute trade if signal changes
            if position_qty == 0 and signal != 0:
                # Open position
                position_cost = cash * position_size
                position_qty = position_cost / close_price * signal
                
                # Account for transaction costs
                transaction_cost = abs(position_qty * close_price) * (self.commission + self.slippage)
                cash -= transaction_cost
                
                self.trades.append({
                    'date': idx,
                    'type': 'open',
                    'price': close_price,
                    'quantity': position_qty,
                    'cost': transaction_cost
                })
            
            elif position_qty != 0 and signal == 0:
                # Close position
                close_value = position_qty * close_price
                transaction_cost = abs(close_value) * (self.commission + self.slippage)
                
                cash += close_value - transaction_cost
                
                self.trades.append({
                    'date': idx,
                    'type': 'close',
                    'price': close_price,
                    'quantity': position_qty,
                    'proceeds': close_value,
                    'cost': transaction_cost
                })
                
                position_qty = 0
            
            # Calculate portfolio value
            position_value = position_qty * close_price if position_qty != 0 else 0
            portfolio_value = cash + position_value
            portfolio_values.append(portfolio_value)
        
        # Close any open positions
        if position_qty != 0:
            final_price = combined.iloc[-1]['close']
            cash += position_qty * final_price
            portfolio_values[-1] = cash
        
        self.portfolio_value = portfolio_values
        
        # Calculate metrics
        self.metrics = self._calculate_metrics(portfolio_values, data.index)
        
        return self.metrics
    
    def _calculate_metrics(self,
                          portfolio_values: list,
                          dates: pd.DatetimeIndex) -> Dict:
        """
        Calculate performance metrics.
        
        Args:
            portfolio_values: List of portfolio values
            dates: Trading dates
            
        Returns:
            Dictionary with metrics
        """
        portfolio_array = np.array(portfolio_values)
        returns = np.diff(portfolio_array) / portfolio_array[:-1]
        
        # Returns metrics
        total_return = (portfolio_array[-1] - portfolio_array[0]) / portfolio_array[0]
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        daily_volatility = np.std(returns)
        annual_volatility = daily_volatility * np.sqrt(252)
        
        # Risk metrics
        risk_free_rate = 0.02
        sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0
        
        # Drawdown
        cummax = np.maximum.accumulate(portfolio_array)
        drawdown = (portfolio_array - cummax) / cummax
        max_drawdown = np.min(drawdown)
        
        # Win rate
        winning_trades = sum(1 for trade in self.trades if trade.get('proceeds', 0) > 0)
        total_trades = len([t for t in self.trades if t['type'] == 'close'])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'num_trades': total_trades,
            'final_value': portfolio_array[-1],
        }
        
        logger.info(f"Backtest Results:")
        logger.info(f"  Total Return: {total_return:.2%}")
        logger.info(f"  Annual Return: {annual_return:.2%}")
        logger.info(f"  Annual Volatility: {annual_volatility:.2%}")
        logger.info(f"  Sharpe Ratio: {sharpe_ratio:.2f}")
        logger.info(f"  Max Drawdown: {max_drawdown:.2%}")
        logger.info(f"  Win Rate: {win_rate:.2%}")
        
        return metrics
    
    def get_portfolio_history(self) -> pd.DataFrame:
        """Return portfolio value history."""
        return pd.DataFrame({
            'portfolio_value': self.portfolio_value
        })


class TransactionCostModel:
    """
    Model for transaction costs.
    """
    
    @staticmethod
    def calculate_slippage(trade_size: float,
                          daily_volume: float,
                          bid_ask_spread: float = 0.0005) -> float:
        """
        Estimate slippage for a trade.
        
        Args:
            trade_size: Size of trade (notional)
            daily_volume: Daily trading volume
            bid_ask_spread: Assumed bid-ask spread
            
        Returns:
            Slippage cost
        """
        volume_ratio = min(trade_size / daily_volume, 0.1)  # Max 10% of daily volume
        slippage = bid_ask_spread + (volume_ratio * 0.0001)  # Additional slippage for size
        
        return slippage
    
    @staticmethod
    def calculate_commission(notional_value: float,
                            rate: float = 0.001) -> float:
        """
        Calculate trading commission.
        
        Args:
            notional_value: Trade value
            rate: Commission rate
            
        Returns:
            Commission amount
        """
        return notional_value * rate


class PerformanceMetrics:
    """
    Calculate advanced performance metrics.
    """
    
    @staticmethod
    def sortino_ratio(returns: pd.Series,
                      risk_free_rate: float = 0.02) -> float:
        """
        Sortino Ratio (penalizes downside volatility).
        
        Args:
            returns: Series of returns
            risk_free_rate: Risk-free rate
            
        Returns:
            Sortino ratio
        """
        excess_returns = returns - risk_free_rate / 252
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252)
        
        annual_excess_return = excess_returns.mean() * 252
        
        if downside_std == 0:
            return 0
        
        return annual_excess_return / downside_std
    
    @staticmethod
    def calmar_ratio(returns: pd.Series,
                     max_drawdown: float) -> float:
        """
        Calmar Ratio (return / max drawdown).
        
        Args:
            returns: Series of returns
            max_drawdown: Maximum drawdown (absolute)
            
        Returns:
            Calmar ratio
        """
        annual_return = returns.mean() * 252
        
        if max_drawdown == 0:
            return 0
        
        return annual_return / abs(max_drawdown)
    
    @staticmethod
    def information_ratio(returns: pd.Series,
                         benchmark_returns: pd.Series) -> float:
        """
        Information Ratio (tracking error ratio).
        
        Args:
            returns: Strategy returns
            benchmark_returns: Benchmark returns
            
        Returns:
            Information ratio
        """
        active_returns = returns - benchmark_returns
        tracking_error = active_returns.std() * np.sqrt(252)
        
        if tracking_error == 0:
            return 0
        
        return active_returns.mean() * 252 / tracking_error


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=252)
    price = 100 + np.cumsum(np.random.normal(0, 1, 252))
    
    data = pd.DataFrame({
        'close': price,
        'volume': np.random.randint(1000000, 5000000, 252)
    }, index=dates)
    
    signals = pd.DataFrame({
        'signal': np.random.choice([-1, 0, 1], 252)
    }, index=dates)
    
    backtester = Backtester(initial_capital=100000)
    metrics = backtester.backtest(data, signals)
    
    print(f"Backtest Metrics: {metrics}")
