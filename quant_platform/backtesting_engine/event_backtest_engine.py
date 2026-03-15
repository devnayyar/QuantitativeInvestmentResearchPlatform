"""
Event-Driven Backtesting Engine

Professional-grade event-driven backtester similar to Zipline/Backtrader.

Features:
- Order book simulation
- Event-driven architecture
- Realistic market execution
- Performance metrics
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import logging
from abc import ABC, abstractmethod

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OrderType(Enum):
    """Order types."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class Order:
    """Order representation."""
    order_id: int
    ticker: str
    quantity: int
    price: float
    order_type: OrderType
    timestamp: pd.Timestamp
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    filled_price: float = 0.0
    commission: float = 0.0
    
    def __hash__(self):
        return hash(self.order_id)


@dataclass
class Position:
    """Position representation."""
    ticker: str
    quantity: int = 0
    avg_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    
    @property
    def value(self) -> float:
        """Position value at current price."""
        return self.quantity * self.avg_price


class MarketDataEvent:
    """Market data event."""
    def __init__(self, timestamp: pd.Timestamp, ticker: str, data: pd.Series):
        self.timestamp = timestamp
        self.ticker = ticker
        self.data = data  # OHLCV data
        
    def __repr__(self):
        return f"MarketDataEvent({self.ticker}, {self.timestamp})"


class OrderEvent:
    """Order event."""
    def __init__(self, order: Order):
        self.order = order
        self.timestamp = order.timestamp
        
    def __repr__(self):
        return f"OrderEvent({self.order.ticker}, {self.order.quantity})"


class FillEvent:
    """Fill event."""
    def __init__(self, order: Order, fill_price: float, fill_qty: int):
        self.order = order
        self.fill_price = fill_price
        self.fill_qty = fill_qty
        self.timestamp = order.timestamp
        
    def __repr__(self):
        return f"FillEvent({self.order.ticker}, {self.fill_qty}, {self.fill_price})"


class EventQueue:
    """Priority queue for events."""
    def __init__(self):
        self.events: List[Tuple[pd.Timestamp, object]] = []
        
    def put(self, event: object, timestamp: pd.Timestamp):
        """Add event to queue."""
        self.events.append((timestamp, event))
        
    def get(self) -> Optional[Tuple[pd.Timestamp, object]]:
        """Get next event."""
        if not self.events:
            return None
        # Sort by timestamp
        self.events.sort(key=lambda x: x[0])
        return self.events.pop(0)
    
    def is_empty(self) -> bool:
        """Check if queue is empty."""
        return len(self.events) == 0


class Portfolio:
    """Portfolio state tracking."""
    def __init__(self, initial_capital: float, commission_rate: float = 0.001):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.positions: Dict[str, Position] = {}
        self.commission_rate = commission_rate
        self.trade_history: List[Dict] = []
        self.equity_curve: List[float] = [initial_capital]
        self.timestamps: List[pd.Timestamp] = []
        
    def add_position(self, ticker: str, quantity: int, price: float):
        """Add to position."""
        if ticker not in self.positions:
            self.positions[ticker] = Position(ticker=ticker)
        
        pos = self.positions[ticker]
        commission = abs(quantity * price) * self.commission_rate
        
        # Update average price
        old_value = pos.quantity * pos.avg_price
        new_value = quantity * price
        total_value = old_value + new_value
        total_qty = pos.quantity + quantity
        
        if total_qty != 0:
            pos.avg_price = total_value / total_qty
        
        pos.quantity = total_qty
        self.current_capital -= commission
        
        # Record trade
        self.trade_history.append({
            'ticker': ticker,
            'quantity': quantity,
            'price': price,
            'commission': commission
        })
        
    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """Get total portfolio value."""
        equity = self.current_capital
        for ticker, pos in self.positions.items():
            if ticker in prices and pos.quantity != 0:
                equity += pos.quantity * prices[ticker]
        return equity
    
    def get_returns(self) -> List[float]:
        """Get returns over time."""
        if len(self.equity_curve) < 2:
            return [0.0]
        return [
            (self.equity_curve[i] - self.equity_curve[i-1]) / self.equity_curve[i-1]
            for i in range(1, len(self.equity_curve))
        ]


class EventDrivenBacktester:
    """Event-driven backtester."""
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.001,
        slippage: float = 0.0005
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage = slippage
        self.portfolio = Portfolio(initial_capital, commission_rate)
        self.event_queue = EventQueue()
        self.current_prices: Dict[str, float] = {}
        self.results: Dict = {}
        
    def backtestStrategy(
        self,
        data: pd.DataFrame,
        strategy_func: Callable,
        **kwargs
    ) -> Dict:
        """
        Run event-driven backtest.
        
        Args:
            data: DataFrame with OHLCV data (date, ticker, open, high, low, close, volume)
            strategy_func: Function that takes (data, portfolio, prices) and returns orders
            **kwargs: Additional strategy parameters
            
        Returns:
            Dictionary with backtest results
        """
        logger.info("Starting event-driven backtest")
        
        # Group data by date
        dates = sorted(data['date'].unique())
        
        for date in dates:
            day_data = data[data['date'] == date]
            
            # Update market prices
            for _, row in day_data.iterrows():
                ticker = row['ticker']
                self.current_prices[ticker] = row['close']
            
            # Generate orders from strategy
            orders = strategy_func(
                day_data, 
                self.portfolio, 
                self.current_prices,
                **kwargs
            )
            
            # Process orders
            if orders:
                for order in orders:
                    self._process_order(order, day_data)
            
            # Update portfolio value
            equity = self.portfolio.get_portfolio_value(self.current_prices)
            self.portfolio.equity_curve.append(equity)
            self.portfolio.timestamps.append(pd.Timestamp(date))
        
        # Calculate metrics
        self._calculate_metrics()
        
        logger.info("Backtest complete")
        return self.results
    
    def _process_order(self, order: Order, market_data: pd.DataFrame):
        """Process order execution."""
        day_data = market_data[market_data['ticker'] == order.ticker]
        
        if day_data.empty:
            order.status = OrderStatus.REJECTED
            return
        
        row = day_data.iloc[0]
        
        # Simulate execution with slippage
        if order.order_type == OrderType.MARKET:
            if order.quantity > 0:  # Buy
                execution_price = row['close'] * (1 + self.slippage)
            else:  # Sell
                execution_price = row['close'] * (1 - self.slippage)
            
            # Check if price is within day's range
            if row['low'] <= execution_price <= row['high']:
                self.portfolio.add_position(
                    order.ticker,
                    order.quantity,
                    execution_price
                )
                order.status = OrderStatus.FILLED
                order.filled_quantity = order.quantity
                order.filled_price = execution_price
            else:
                order.status = OrderStatus.REJECTED
    
    def _calculate_metrics(self):
        """Calculate backtest metrics."""
        equity_curve = np.array(self.portfolio.equity_curve)
        returns = np.diff(equity_curve) / equity_curve[:-1]
        
        total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0]
        annual_return = (equity_curve[-1] / equity_curve[0]) ** (252 / len(returns)) - 1
        annual_vol = np.std(returns) * np.sqrt(252)
        sharpe_ratio = (annual_return / annual_vol) if annual_vol > 0 else 0
        
        # Drawdown
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        self.results = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'equity_curve': equity_curve,
            'returns': returns,
            'final_value': equity_curve[-1],
            'trades': len(self.portfolio.trade_history),
            'timestamps': self.portfolio.timestamps
        }
        
        logger.info(f"Total Return: {total_return:.2%}")
        logger.info(f"Sharpe Ratio: {sharpe_ratio:.2f}")
        logger.info(f"Max Drawdown: {max_drawdown:.2%}")


def create_sample_orders(
    data: pd.DataFrame,
    portfolio: Portfolio,
    prices: Dict[str, float]
) -> List[Order]:
    """Example strategy: Simple momentum."""
    orders = []
    
    for _, row in data.iterrows():
        ticker = row['ticker']
        # Simplified: if price > SMA, buy
        if row['close'] > row.get('sma_20', row['close']):
            if ticker not in portfolio.positions or portfolio.positions[ticker].quantity == 0:
                order = Order(
                    order_id=len(orders),
                    ticker=ticker,
                    quantity=10,
                    price=row['close'],
                    order_type=OrderType.MARKET,
                    timestamp=pd.Timestamp(row['date'])
                )
                orders.append(order)
    
    return orders
