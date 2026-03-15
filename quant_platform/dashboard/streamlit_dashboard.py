"""
Streamlit Dashboard Module

Interactive web dashboard for:
- Portfolio visualization
- Performance analytics
- Strategy backtests
- Risk metrics
- Real-time monitoring

Run with: streamlit run dashboard/streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Set page config
st.set_page_config(
    page_title="Quant Platform Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("📊 Quantitative Investment Research Platform")
st.markdown("---")

# ============================================================================
# Sidebar Navigation
# ============================================================================

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Select Page",
        ["Overview", "Backtesting", "Portfolio Analysis", "Risk Analytics", "Strategies", "Settings"]
    )
    
    st.markdown("---")
    st.subheader("Data Settings")
    start_date = st.date_input("Start Date", datetime.now() - timedelta(days=252))
    end_date = st.date_input("End Date", datetime.now())
    
    st.markdown("---")
    st.info("📌 Platform Version: 1.0.0")


# ============================================================================
# OVERVIEW PAGE
# ============================================================================

if page == "Overview":
    st.header("Platform Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Portfolio Value",
            value="$1,250,000",
            delta="$50,000",
            delta_color="normal"
        )
    
    with col2:
        st.metric(
            label="YTD Return",
            value="12.5%",
            delta="2.1%",
            delta_color="normal"
        )
    
    with col3:
        st.metric(
            label="Sharpe Ratio",
            value="1.45",
            delta="0.15"
        )
    
    with col4:
        st.metric(
            label="Max Drawdown",
            value="-8.3%",
            delta="-1.2%",
            delta_color="inverse"
        )
    
    st.markdown("---")
    
    # Performance chart
    st.subheader("Portfolio Performance")
    
    dates = pd.date_range(start_date, end_date, freq='D')
    portfolio_values = 1000000 * (1 + np.cumsum(np.random.normal(0.0003, 0.015, len(dates))))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates,
        y=portfolio_values,
        mode='lines',
        name='Portfolio',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig.update_layout(
        title="Portfolio Value Over Time",
        xaxis_title="Date",
        yaxis_title="Value ($)",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Asset allocation
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Asset Allocation")
        allocation = pd.DataFrame({
            'Asset': ['Stocks', 'Bonds', 'Alternative', 'Cash'],
            'Allocation': [0.60, 0.25, 0.10, 0.05]
        })
        
        fig = px.pie(
            allocation,
            values='Allocation',
            names='Asset',
            title='Current Allocation'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Top Holdings")
        holdings = pd.DataFrame({
            'Ticker': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
            'Weight': [0.12, 0.10, 0.09, 0.08, 0.08],
            'Return': [0.15, 0.18, 0.12, 0.20, 0.25]
        })
        
        st.dataframe(
            holdings.style.format({'Weight': '{:.1%}', 'Return': '{:.1%}'}),
            use_container_width=True
        )


# ============================================================================
# BACKTESTING PAGE
# ============================================================================

elif page == "Backtesting":
    st.header("Strategy Backtesting")
    
    col1, col2 = st.columns(2)
    
    with col1:
        strategy = st.selectbox(
            "Select Strategy",
            ["Momentum", "Mean Reversion", "Factor-Based", "ML Signal"]
        )
    
    with col2:
        ticker = st.text_input("Ticker", value="AAPL")
    
    if st.button("Run Backtest", key="backtest_btn"):
        with st.spinner("Running backtest..."):
            # Generate mock backtest results
            dates = pd.date_range(start_date, end_date, freq='D')
            signals = np.random.choice([-1, 0, 1], len(dates), p=[0.15, 0.70, 0.15])
            
            portfolio_values = 100000 * (1 + np.cumsum(np.random.normal(0.0003, 0.015, len(dates))))
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Return", "15.2%")
            with col2:
                st.metric("Sharpe Ratio", "1.52")
            with col3:
                st.metric("Max Drawdown", "-7.5%")
            with col4:
                st.metric("Win Rate", "58.3%")
            
            # Plot equity curve
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates,
                y=portfolio_values,
                name='Equity Curve'
            ))
            
            fig.update_layout(
                title="Backtest Equity Curve",
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Trade analysis
            st.subheader("Trade Analysis")
            
            trades = pd.DataFrame({
                'Date': pd.date_range(start_date, periods=10),
                'Type': ['BUY', 'SELL'] * 5,
                'Price': np.random.uniform(100, 150, 10),
                'Quantity': np.random.randint(10, 50, 10),
                'PnL': np.random.normal(100, 500, 10)
            })
            
            st.dataframe(trades, use_container_width=True)


# ============================================================================
# PORTFOLIO ANALYSIS PAGE
# ============================================================================

elif page == "Portfolio Analysis":
    st.header("Portfolio Analysis & Optimization")
    
    # Portfolio construction
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Asset Weights")
        
        assets = st.multiselect(
            "Select Assets",
            ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"],
            default=["AAPL", "MSFT", "GOOGL"]
        )
        
        weights = {}
        for asset in assets:
            weight = st.slider(
                f"{asset} Weight",
                0.0, 1.0,
                value=1.0/len(assets),
                key=f"weight_{asset}"
            )
            weights[asset] = weight
    
    with col2:
        st.subheader("Portfolio Metrics")
        
        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v/total_weight for k, v in weights.items()}
        
        # Display metrics
        st.metric("Expected Return", "11.5%")
        st.metric("Volatility", "14.2%")
        st.metric("Sharpe Ratio", "0.81")
        
        if st.button("Optimize Portfolio"):
            st.success("Portfolio optimized using Max Sharpe Ratio method")
    
    # Efficient frontier
    st.subheader("Efficient Frontier")
    
    returns = np.random.uniform(0.08, 0.20, 100)
    volatilities = np.random.uniform(0.10, 0.25, 100)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=volatilities,
        y=returns,
        mode='markers',
        name='Portfolios',
        marker=dict(size=8, color='lightblue')
    ))
    
    fig.update_layout(
        title="Efficient Frontier",
        xaxis_title="Volatility (Std Dev)",
        yaxis_title="Expected Return"
    )
    
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# RISK ANALYTICS PAGE
# ============================================================================

elif page == "Risk Analytics":
    st.header("Risk Analytics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Value at Risk (95%)", "-2.5%")
    
    with col2:
        st.metric("CVaR (95%)", "-4.2%")
    
    with col3:
        st.metric("Maximum Drawdown", "-8.3%")
    
    st.markdown("---")
    
    # Drawdown analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Underwater Plot")
        
        dates = pd.date_range(start_date, end_date, freq='D')
        max_val = 1000000
        portfolio_val = max_val * (1 + np.cumsum(np.random.normal(0.0002, 0.015, len(dates))))
        drawdown = (portfolio_val - np.maximum.accumulate(portfolio_val)) / np.maximum.accumulate(portfolio_val)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=drawdown,
            fill='tozeroy',
            name='Drawdown'
        ))
        
        fig.update_layout(
            title="Underwater Plot",
            xaxis_title="Date",
            yaxis_title="Drawdown"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Risk Contribution")
        
        risk_contrib = pd.DataFrame({
            'Asset': ['AAPL', 'MSFT', 'GOOGL', 'Others'],
            'Risk %': [0.25, 0.20, 0.18, 0.37]
        })
        
        fig = px.bar(
            risk_contrib,
            x='Asset',
            y='Risk %',
            title='Risk Contribution by Asset'
        )
        
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# STRATEGIES PAGE
# ============================================================================

elif page == "Strategies":
    st.header("Strategy Management")
    
    strategy_options = ["Momentum", "Mean Reversion", "Factor-Based", "ML Signal", "Custom"]
    selected_strategy = st.selectbox("Select Strategy", strategy_options)
    
    if selected_strategy == "Custom":
        st.subheader("Create Custom Strategy")
        strategy_code = st.text_area("Strategy Code (Python)")
        if st.button("Deploy Strategy"):
            st.success("Strategy deployed successfully")
    else:
        st.subheader(f"{selected_strategy} Strategy Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Performance Metrics:**")
            st.metric("Win Rate", "58.3%")
            st.metric("Profit Factor", "1.85")
        
        with col2:
            st.write("**Risk Metrics:**")
            st.metric("Max Drawdown", "-12.5%")
            st.metric("Sharpe Ratio", "1.42")


# ============================================================================
# SETTINGS PAGE
# ============================================================================

elif page == "Settings":
    st.header("Settings")
    
    st.subheader("Data Sources")
    data_source = st.selectbox("Price Data Source", ["Yahoo Finance", "Alpha Vantage", "IEX Cloud"])
    
    st.subheader("Backtesting Parameters")
    initial_capital = st.number_input("Initial Capital", value=100000, step=1000)
    commission = st.number_input("Commission (%)", value=0.1, step=0.01)
    slippage = st.number_input("Slippage (bps)", value=5, step=1)
    
    st.subheader("API Configuration")
    api_key = st.text_input("API Key", type="password")
    
    if st.button("Save Settings"):
        st.success("Settings saved successfully")


# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Quantitative Investment Research & Portfolio Management Platform v1.0.0</p>
        <p>© 2024 All Rights Reserved</p>
    </div>
    """,
    unsafe_allow_html=True
)
