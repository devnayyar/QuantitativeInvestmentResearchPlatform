"""
Main entry point for Quantitative Platform

Full example demonstrating all platform capabilities.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import traceback

# Platform imports
from data_pipeline.market_data_ingestion import MarketDataIngestion
from data_pipeline.macro_data_ingestion import MacroDataIngestion
from feature_engineering.technical_indicators import FeatureEngineer
from factor_models.capm_model import CAPM
from strategy_engine.strategy_interface import MomentumStrategy, MeanReversionStrategy
from backtesting_engine.backtester import Backtester
from portfolio_optimization.mean_variance import MeanVarianceOptimizer
from risk_analytics.var_model import VaRModel, DrawdownAnalysis
from ml_alpha_engine.alpha_models import XGBoostAlpha

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run complete platform demonstration."""
    
    print("\n" + "="*70)
    print("QUANTITATIVE INVESTMENT RESEARCH & PORTFOLIO MANAGEMENT PLATFORM")
    print("="*70 + "\n")
    
    # ========================================================================
    # STEP 1: DATA INGESTION
    # ========================================================================
    print("[STEP 1] DATA INGESTION")
    print("-" * 70)
    
    try:
        # Market data
        ingestion = MarketDataIngestion()
        tickers = ['AAPL', 'MSFT', 'GOOGL']
        start_date = '2023-01-01'
        end_date = '2024-01-01'
        
        logger.info(f"Fetching data for {tickers} from {start_date} to {end_date}")
        data = ingestion.fetch_stock_data(tickers, start_date, end_date, progress=False)
        logger.info(f"Fetched {len(data)} records")
        
        # Clean data
        data = ingestion.cleanup_data(data)
        logger.info("Data cleaned and validated")
        
        # Macro data
        macro = MacroDataIngestion()
        macro.create_sample_macro_data()
        vix = macro.get_macro_data('VIX')
        logger.info(f"Fetched {len(vix)} macro data records")
        
    except Exception as e:
        logger.error(f"Data ingestion error: {e}")
        traceback.print_exc()
        return
    
    # ========================================================================
    # STEP 2: FEATURE ENGINEERING
    # ========================================================================
    print("\n[STEP 2] FEATURE ENGINEERING")
    print("-" * 70)
    
    try:
        engineer = FeatureEngineer()
        
        # Get AAPL data for feature engineering
        aapl_data = data[data['ticker'] == 'AAPL'].copy()
        aapl_data = aapl_data.sort_values('date')
        
        features = engineer.create_all_features(aapl_data)
        logger.info(f"Created {len(features.columns)} features")
        
        print(f"\nSample Features for AAPL:")
        print(features[['momentum_10d', 'rsi_14', 'volatility_20']].tail(10))
        
    except Exception as e:
        logger.error(f"Feature engineering error: {e}")
    
    # ========================================================================
    # STEP 3: FACTOR ANALYSIS
    # ========================================================================
    print("\n[STEP 3] FACTOR ANALYSIS (CAPM)")
    print("-" * 70)
    
    try:
        # Prepare return data
        price_pivot = data.pivot_table(values='close', index='date', columns='ticker')
        returns = price_pivot.pct_change().dropna()
        
        if 'AAPL' in returns.columns and 'MSFT' in returns.columns:
            aapl_returns = returns['AAPL']
            market_returns = returns.mean(axis=1)  # Proxy for market
            
            beta, alpha = CAPM.calculate_beta(aapl_returns, market_returns)
            logger.info(f"AAPL CAPM Results: Beta={beta:.3f}, Alpha={alpha:.6f}")
            
            expected_return = CAPM.expected_return(
                beta=beta,
                market_return=market_returns.mean() * 252,
                risk_free_rate=0.02
            )
            logger.info(f"CAPM Expected Return: {expected_return:.2%} (annualized)")
    
    except Exception as e:
        logger.error(f"Factor analysis error: {e}")
    
    # ========================================================================
    # STEP 4: STRATEGY GENERATION
    # ========================================================================
    print("\n[STEP 4] TRADING STRATEGIES")
    print("-" * 70)
    
    try:
        # Prepare data for strategies
        aapl_strategy_data = aapl_data.copy()
        
        # Momentum strategy
        momentum = MomentumStrategy(fast_period=20, slow_period=50)
        momentum_signals = momentum.generate_signals(aapl_strategy_data)
        
        logger.info(f"Momentum Signals Generated")
        print(f"Momentum Signal Distribution:")
        print(momentum_signals['signal'].value_counts())
        
        # Mean reversion strategy
        mean_rev = MeanReversionStrategy(window=20)
        mr_signals = mean_rev.generate_signals(aapl_strategy_data)
        
        logger.info(f"Mean Reversion Signals Generated")
        print(f"Mean Reversion Signal Distribution:")
        print(mr_signals['signal'].value_counts())
        
    except Exception as e:
        logger.error(f"Strategy generation error: {e}")
    
    # ========================================================================
    # STEP 5: BACKTESTING
    # ========================================================================
    print("\n[STEP 5] BACKTESTING")
    print("-" * 70)
    
    try:
        backtester = Backtester(initial_capital=100000, commission=0.001, slippage=0.0005)
        
        # Backtest momentum strategy
        logger.info("Running momentum strategy backtest...")
        momentum_results = backtester.backtest(aapl_strategy_data, momentum_signals)
        
        print(f"\nMomentum Strategy Results:")
        print(f"  Total Return: {momentum_results['total_return']:.2%}")
        print(f"  Annual Return: {momentum_results['annual_return']:.2%}")
        print(f"  Annual Volatility: {momentum_results['annual_volatility']:.2%}")
        print(f"  Sharpe Ratio: {momentum_results['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {momentum_results['max_drawdown']:.2%}")
        print(f"  Win Rate: {momentum_results['win_rate']:.2%}")
        print(f"  Number of Trades: {momentum_results['num_trades']}")
        
    except Exception as e:
        logger.error(f"Backtesting error: {e}")
    
    # ========================================================================
    # STEP 6: PORTFOLIO OPTIMIZATION
    # ========================================================================
    print("\n[STEP 6] PORTFOLIO OPTIMIZATION")
    print("-" * 70)
    
    try:
        # Use multi-asset returns
        if len(returns.columns) >= 3:
            optimizer = MeanVarianceOptimizer(returns)
            
            # Minimum variance portfolio
            min_var = optimizer.min_variance_portfolio()
            logger.info("Min Variance Portfolio Calculated")
            print(f"\nMinimum Variance Portfolio:")
            print(f"  Return: {min_var['return']:.2%} (annualized)")
            print(f"  Volatility: {min_var['volatility']:.2%} (annualized)")
            print(f"  Sharpe Ratio: {min_var['sharpe_ratio']:.2f}")
            
            # Maximum Sharpe portfolio
            max_sharpe = optimizer.max_sharpe_portfolio()
            logger.info("Max Sharpe Portfolio Calculated")
            print(f"\nMaximum Sharpe Ratio Portfolio:")
            print(f"  Return: {max_sharpe['return']:.2%} (annualized)")
            print(f"  Volatility: {max_sharpe['volatility']:.2%} (annualized)")
            print(f"  Sharpe Ratio: {max_sharpe['sharpe_ratio']:.2f}")
            
            print(f"\nPortfolio Weights (Max Sharpe):")
            for ticker, weight in zip(returns.columns, max_sharpe['weights']):
                print(f"  {ticker}: {weight:.2%}")
    
    except Exception as e:
        logger.error(f"Portfolio optimization error: {e}")
    
    # ========================================================================
    # STEP 7: RISK ANALYTICS
    # ========================================================================
    print("\n[STEP 7] RISK ANALYTICS")
    print("-" * 70)
    
    try:
        # Calculate risk metrics
        aapl_returns = returns['AAPL'].dropna() if 'AAPL' in returns.columns else returns.iloc[:, 0]
        
        var_95 = VaRModel.historical_var(aapl_returns, 0.95)
        cvar_95 = VaRModel.parametric_var(aapl_returns, 0.95)
        
        logger.info(f"VaR 95%: {var_95:.4f}")
        logger.info(f"CVaR 95%: {cvar_95:.4f}")
        
        print(f"\nRisk Metrics (AAPL):")
        print(f"  Value at Risk (95%): {var_95:.4f}")
        print(f"  Parametric VaR: {cvar_95:.4f}")
        print(f"  Daily Volatility: {aapl_returns.std():.4f}")
        print(f"  Annualized Volatility: {aapl_returns.std() * np.sqrt(252):.4f}")
        
        # Drawdown analysis
        portfolio_values = 100000 * (1 + aapl_returns.cumsum())
        max_dd = DrawdownAnalysis.maximum_drawdown(portfolio_values)
        logger.info(f"Maximum Drawdown: {max_dd:.4f}")
        print(f"  Maximum Drawdown: {max_dd:.2%}")
        
    except Exception as e:
        logger.error(f"Risk analytics error: {e}")
    
    # ========================================================================
    # STEP 8: SUMMARY
    # ========================================================================
    print("\n" + "="*70)
    print("PLATFORM DEMONSTRATION COMPLETE")
    print("="*70)
    
    print("\n✅ Key Features Demonstrated:")
    print("   ✓ Data ingestion (market and macro)")
    print("   ✓ Feature engineering (technical indicators)")
    print("   ✓ Factor analysis (CAPM)")
    print("   ✓ Strategy generation (Momentum, Mean Reversion)")
    print("   ✓ Backtesting with realistic costs")
    print("   ✓ Portfolio optimization")
    print("   ✓ Risk analytics")
    
    print("\n[INFO] Next Steps:")
    print("   1. Explore the dashboard: streamlit run dashboard/streamlit_dashboard.py")
    print("   2. Run the API: python -m uvicorn api.strategy_api:app --reload")
    print("   3. Use Docker: docker-compose -f docker/docker-compose.yml up")
    print("   4. Review example notebooks in notebooks/")
    
    print("\n📖 For more information, see README.md")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
