"""
Advanced Transaction Cost Model

Includes:
- Market impact modeling
- Bid-ask spread simulation
- Liquidity constraints
- Execution algorithms

Real transaction costs are critical for realistic backtesting.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MarketMicrostructure:
    """Market microstructure parameters."""
    bid_ask_spread: float  # Fixed bid-ask spread (%)
    market_impact_coeff: float  # Impact coefficient
    max_daily_volume_pct: float  # Max % of daily volume executable
    liquidity_depth: Dict[str, float]  # $ depth at each level


class TransactionCostModel:
    """
    Advanced transaction cost modeling.
    
    Incorporates:
    1. Fixed commission (traditional)
    2. Variable spread (bid-ask)
    3. Market impact (price movement from execution)
    4. Liquidity constraints
    5. Execution algorithm effects
    """
    
    def __init__(
        self,
        commission_rate: float = 0.001,  # 10 bps fixed
        spread_rate: float = 0.0005,  # 5 bps bid-ask
        market_impact_coeff: float = 0.000001,  # Impact per share
        slippage: float = 0.0002  # Additional slippage
    ):
        self.commission_rate = commission_rate
        self.spread_rate = spread_rate
        self.market_impact_coeff = market_impact_coeff
        self.slippage = slippage
        
    def calculate_total_cost(
        self,
        ticker: str,
        quantity: int,
        price: float,
        daily_volume: int,
        trade_type: str = 'BUY'  # BUY or SELL
    ) -> Tuple[float, Dict]:
        """
        Calculate total transaction cost.
        
        Args:
            ticker: Stock ticker
            quantity: Shares to trade
            price: Trade price
            daily_volume: Daily volume in shares
            trade_type: BUY or SELL
            
        Returns:
            (total_cost, cost_breakdown)
        """
        notional = quantity * price
        
        # 1. Commission
        commission = notional * self.commission_rate
        
        # 2. Bid-ask spread
        # On buy: pay ask, which is price + (spread/2)
        # On sell: get bid, which is price - (spread/2)
        spread_cost = notional * self.spread_rate
        
        # 3. Market impact
        impact = self._calculate_market_impact(
            quantity, price, daily_volume, trade_type
        )
        
        # 4. Execution slippage
        execution_slippage = notional * self.slippage
        
        total_cost = commission + spread_cost + impact + execution_slippage
        
        breakdown = {
            'commission': commission,
            'spread': spread_cost,
            'market_impact': impact,
            'slippage': execution_slippage,
            'total_cost': total_cost,
            'cost_pct': total_cost / notional if notional > 0 else 0
        }
        
        return total_cost, breakdown
    
    def _calculate_market_impact(
        self,
        quantity: int,
        price: float,
        daily_volume: int,
        trade_type: str
    ) -> float:
        """
        Calculate market impact cost.
        
        Uses: Impact = coefficient * (quantity / daily_volume) ^ 1.5
        This is based on market microstructure theory.
        """
        if daily_volume == 0:
            daily_volume = quantity * 10  # Default to 10x if no volume
        
        volume_ratio = quantity / daily_volume
        
        # Asymmetric impact: selling has higher impact
        impact_multiplier = 1.5 if trade_type == 'SELL' else 1.0
        
        # Impact formula (standard in literature)
        impact_factor = (volume_ratio ** 1.5) * impact_multiplier
        impact = quantity * price * self.market_impact_coeff * impact_factor
        
        return impact
    
    def adjust_execution_price(
        self,
        base_price: float,
        quantity: int,
        daily_volume: int,
        trade_type: str = 'BUY'
    ) -> float:
        """
        Get execution price after accounting for costs.
        
        For BUY: effective_price = base_price + (total_cost / quantity)
        For SELL: effective_price = base_price - (total_cost / quantity)
        """
        _, breakdown = self.calculate_total_cost(
            ticker='UNKNOWN',
            quantity=quantity,
            price=base_price,
            daily_volume=daily_volume,
            trade_type=trade_type
        )
        
        total_cost_per_share = breakdown['total_cost'] / abs(quantity) if quantity != 0 else 0
        
        if trade_type == 'BUY':
            return base_price + total_cost_per_share
        else:  # SELL
            return base_price - total_cost_per_share


class VWAPExecutor:
    """
    Volume-Weighted Average Price (VWAP) execution algorithm.
    
    Breaks orders into smaller pieces throughout the day
    to minimize market impact.
    """
    
    def __init__(self, daily_volume_fraction: float = 0.15):
        """
        Initialize VWAP executor.
        
        Args:
            daily_volume_fraction: Max % of daily volume per time period
        """
        self.daily_volume_fraction = daily_volume_fraction
        
    def get_order_schedule(
        self,
        quantity: int,
        daily_volume: int,
        periods: int = 10
    ) -> np.ndarray:
        """
        Get order sizing schedule for VWAP.
        
        Args:
            quantity: Total quantity to execute
            daily_volume: Expected daily volume
            periods: Number of time periods
            
        Returns:
            Array of quantities for each period
        """
        max_per_period = daily_volume * self.daily_volume_fraction
        quantities = np.full(periods, quantity / periods)
        
        # Ensure no period exceeds max_per_period
        quantities = np.minimum(quantities, max_per_period)
        
        # Adjust remaining orders
        shortfall = quantity - quantities.sum()
        if shortfall > 0:
            available_capacity = (max_per_period - quantities)
            for i in range(periods):
                add_qty = min(shortfall, available_capacity[i])
                quantities[i] += add_qty
                shortfall -= add_qty
        
        return quantities


class TWAPExecutor:
    """
    Time-Weighted Average Price (TWAP) execution algorithm.
    
    Spreads order evenly over time to minimize
    temporal market impact.
    """
    
    def __init__(self, periods: int = 10):
        """Initialize TWAP executor."""
        self.periods = periods
        
    def get_order_schedule(self, quantity: int) -> np.ndarray:
        """
        Get uniform order schedule.
        
        Args:
            quantity: Total quantity
            
        Returns:
            Array of equal quantities
        """
        return np.full(self.periods, quantity / self.periods)


class LiquidityConstraint:
    """Enforce liquidity constraints on orders."""
    
    def __init__(self, max_order_pct: float = 0.1):
        """
        Initialize liquidity constraint.
        
        Args:
            max_order_pct: Max % of daily volume per order
        """
        self.max_order_pct = max_order_pct
        
    def is_feasible(
        self,
        quantity: int,
        daily_volume: int
    ) -> bool:
        """Check if order is feasible under liquidity constraint."""
        if daily_volume == 0:
            return quantity == 0
        
        order_pct = quantity / daily_volume
        return abs(order_pct) <= self.max_order_pct
    
    def clamp_order(
        self,
        quantity: int,
        daily_volume: int
    ) -> int:
        """Clamp order to satisfy liquidity constraint."""
        max_qty = int(daily_volume * self.max_order_pct)
        return np.sign(quantity) * min(abs(quantity), max_qty)


class AdaptiveSpreadModel:
    """
    Adaptive bid-ask spread model.
    
    Spread widens with:
    - Volatility increases
    - Volume decreases
    - Time to close
    """
    
    def __init__(
        self,
        base_spread: float = 0.0005,
        vol_sensitivity: float = 2.0,
        volume_sensitivity: float = 0.5
    ):
        self.base_spread = base_spread
        self.vol_sensitivity = vol_sensitivity
        self.volume_sensitivity = volume_sensitivity
        
    def get_spread(
        self,
        volatility: float,
        volume: int,
        base_volume: int = 1000000
    ) -> float:
        """
        Calculate dynamic spread.
        
        Args:
            volatility: Current volatility
            volume: Current trading volume
            base_volume: Reference volume
            
        Returns:
            Bid-ask spread as fraction
        """
        vol_adjustment = 1 + self.vol_sensitivity * volatility
        vol_ratio = base_volume / max(volume, 1)
        volume_adjustment = 1 + self.volume_sensitivity * np.log(vol_ratio)
        
        spread = self.base_spread * vol_adjustment * volume_adjustment
        
        return spread


def apply_transaction_costs_to_returns(
    returns: pd.DataFrame,
    volumes: pd.DataFrame,
    positions: pd.DataFrame,
    transaction_cost_model: TransactionCostModel
) -> pd.DataFrame:
    """
    Apply transaction costs to strategy returns.
    
    Args:
        returns: Strategy returns
        volumes: Trading volumes
        positions: Position sizes
        transaction_cost_model: Cost model
        
    Returns:
        Returns adjusted for transaction costs
    """
    # Track when positions change (trades occur)
    position_changes = positions.diff().fillna(positions.iloc[0])
    
    # Calculate costs for each trade
    costs = pd.DataFrame(index=positions.index, columns=positions.columns)
    
    for col in positions.columns:
        for i in range(len(positions)):
            if abs(position_changes[col].iloc[i]) > 0:
                qty = position_changes[col].iloc[i]
                price = returns.index[i]
                vol = volumes[col].iloc[i] if col in volumes.columns else 1000000
                
                trade_type = 'BUY' if qty > 0 else 'SELL'
                _, breakdown = transaction_cost_model.calculate_total_cost(
                    ticker=col,
                    quantity=int(qty),
                    price=price,
                    daily_volume=int(vol),
                    trade_type=trade_type
                )
                costs[col].iloc[i] = breakdown['cost_pct']
            else:
                costs[col].iloc[i] = 0
    
    # Adjust returns
    adjusted_returns = returns - costs.fillna(0)
    
    return adjusted_returns
