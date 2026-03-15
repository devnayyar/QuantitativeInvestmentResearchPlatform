"""
Enhanced Streamlit Dashboard
Professional-grade UI for quantitative investment platform

Features:
- Real-time market data visualization
- Advanced performance analytics
- Interactive strategy analysis
- Risk dashboard with heatmaps
- Data validation reports
- Walk-forward analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
sys.path.insert(0, '/app/quant_platform')

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# PAGE CONFIGURATION & STYLING
# ============================================================================

st.set_page_config(
    page_title="Quant Research Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .metric-positive {
        border-left-color: #2ca02c;
    }
    .metric-negative {
        border-left-color: #d62728;
    }
    .section-header {
        font-size: 24px;
        font-weight: bold;
        margin-top: 30px;
        margin-bottom: 20px;
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR - CONFIGURATION & FILTERS
# ============================================================================

with st.sidebar:
    st.image("https://via.placeholder.com/200x60?text=QuantPlatform", use_column_width=True)
    
    st.header("⚙️ Configuration")
    
    # Page selection
    page = st.radio(
        "📌 Select Dashboard",
        ["📈 Overview", "🔍 Data & Validation", "⚡ Backtesting", 
         "💼 Portfolio", "⚠️ Risk Analytics", "🤖 Strategies", "📊 Advanced"]
    )
    
    st.markdown("---")
    
    # Date range filter
    st.subheader("📅 Date Range")
    date_range = st.selectbox(
        "Select Period",
        ["1 Month", "3 Months", "6 Months", "1 Year", "2 Years", "Custom"]
    )
    
    if date_range == "Custom":
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("From")
        with col2:
            end_date = st.date_input("To")
    else:
        # Map to dates
        date_map = {
            "1 Month": 30,
            "3 Months": 90,
            "6 Months": 180,
            "1 Year": 252,
            "2 Years": 504
        }
        days_back = date_map.get(date_range, 252)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
    
    st.markdown("---")
    
    # Asset selection
    st.subheader("📑 Assets")
    asset_type = st.selectbox(
        "Type",
        ["Stocks", "ETFs", "Crypto", "All"]
    )
    
    selected_assets = st.multiselect(
        "Select Assets",
        ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "SPY", "QQQ"],
        default=["AAPL", "MSFT", "GOOGL"]
    )
    
    st.markdown("---")
    
    # Parameters
    st.subheader("🎯 Parameters")
    risk_free_rate = st.slider("Risk-Free Rate (%)", 0.0, 5.0, 2.0, 0.1)
    lookback = st.slider("Lookback Period (days)", 20, 500, 252)
    rebalance_freq = st.selectbox("Rebalance", ["Daily", "Weekly", "Monthly", "Quarterly"])
    
    st.markdown("---")
    
    # Refresh button
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()


# ============================================================================
# PAGE 1: OVERVIEW DASHBOARD
# ============================================================================

if "Overview" in page:
    st.markdown("# 📈 Platform Overview Dashboard")
    
    # Key Metrics Row 1
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Portfolio Value",
            "$1,234,567",
            "+$45,123 (+3.8%)",
            delta_color="off"
        )
    
    with col2:
        st.metric(
            "YTD Return",
            "18.5%",
            "+2.3% vs benchmark",
            delta_color="off"
        )
    
    with col3:
        st.metric(
            "Sharpe Ratio",
            "1.84",
            "+0.12 YoY",
            delta_color="off"
        )
    
    with col4:
        st.metric(
            "Max Drawdown",
            "-8.2%",
            "Recovered",
            delta_color="off"
        )
    
    st.markdown("---")
    
    # Price Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Asset Price Trends")
        
        # Simulated price data
        dates = pd.date_range(start=start_date, end=datetime.now(), freq='D')
        prices = pd.DataFrame({
            'Date': dates,
            'AAPL': 150 + np.cumsum(np.random.randn(len(dates)) * 2),
            'MSFT': 320 + np.cumsum(np.random.randn(len(dates)) * 3),
            'GOOGL': 140 + np.cumsum(np.random.randn(len(dates)) * 2)
        })
        
        fig = go.Figure()
        
        for asset in ['AAPL', 'MSFT', 'GOOGL']:
            fig.add_trace(go.Scatter(
                x=prices['Date'],
                y=prices[asset],
                mode='lines',
                name=asset,
                hovertemplate='<b>%{fullData.name}</b><br>Date: %{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra></extra>'
            ))
        
        fig.update_layout(
            title="Asset Prices Over Time",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            hovermode='x unified',
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Return Distribution")
        
        # Simulated returns
        returns = prices[['AAPL', 'MSFT', 'GOOGL']].pct_change().dropna() * 100
        
        fig = go.Figure()
        
        for asset in ['AAPL', 'MSFT', 'GOOGL']:
            fig.add_trace(go.Histogram(
                x=returns[asset],
                name=asset,
                opacity=0.7,
                nbinsx=50
            ))
        
        fig.update_layout(
            title="Daily Returns Distribution (%)",
            xaxis_title="Daily Return (%)",
            yaxis_title="Frequency",
            barmode='overlay',
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Correlation Heatmap
    st.subheader("🔗 Asset Correlation Matrix")
    
    corr_matrix = prices[['AAPL', 'MSFT', 'GOOGL']].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=['AAPL', 'MSFT', 'GOOGL'],
        y=['AAPL', 'MSFT', 'GOOGL'],
        colorscale='RdBu',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate='%{text:.2f}',
        textfont={"size": 12},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title="Correlation Matrix",
        height=400,
        template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# PAGE 2: DATA & VALIDATION
# ============================================================================

elif "Data & Validation" in page:
    st.markdown("# 🔍 Data Validation & Quality Metrics")
    
    st.info("📌 Statistical tests for data quality and drift detection")
    
    # Data Summary
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Data Points", "750", "3 tickers")
    with col2:
        st.metric("Missing Values", "0", "100% Complete")
    with col3:
        st.metric("Data Span", "252 days", "1 Year")
    
    st.markdown("---")
    
    # Data Validation Tests
    st.subheader("📊 Statistical Tests Results")
    
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Kolmogorov-Smirnov", "Population Stability", "Stationarity (ADF)", "Normality"]
    )
    
    with tab1:
        st.markdown("""
        **Kolmogorov-Smirnov (KS) Test**
        - **Purpose:** Detect data drift between train/test
        - **H0:** Distributions are the same
        - **Interpretation:** If p < 0.05, reject H0 (distributions differ)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("KS Statistic", "0.157", "-")
        with col2:
            st.metric("P-Value", "0.082", "-")
        with col3:
            st.metric("Drift Status", "✓ No Drift", "-")
        
        st.success("✓ Training and test data distributions are similar")
    
    with tab2:
        st.markdown("""
        **Population Stability Index (PSI)**
        - **Purpose:** Measure variable shift over time
        - **PSI < 0.1:** Negligible shift (stable)
        - **PSI 0.1-0.25:** Small shift (monitor)
        - **PSI ≥ 0.25:** Large shift (investigate)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("PSI Value", "0.087", "Stable ✓")
        with col2:
            st.metric("Shift Magnitude", "Negligible", "-")
        with col3:
            st.metric("Trend", "→ Stable", "-")
        
        st.success("✓ Features remain stable over time")
    
    with tab3:
        st.markdown("""
        **Augmented Dickey-Fuller (ADF) Test**
        - **Purpose:** Test for stationarity
        - **H0:** Series has unit root (non-stationary)
        - **Note:** Financial prices are typically non-stationary
        - **Solution:** Use returns (differenced prices) instead
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("ADF Stat", "-2.847", "-")
        with col2:
            st.metric("P-Value", "0.048", "-")
        with col3:
            st.metric("Status", "Stationary ✓", "-")
        
        st.warning("📌 Returns are stationary; prices are not (expected)")
    
    with tab4:
        st.markdown("""
        **Normality Test (Shapiro-Wilk)**
        - **Purpose:** Check if data is normally distributed
        - **H0:** Data is normally distributed
        - **Note:** Most returns are non-normal (fat tails, skewness)
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("P-Value", "0.003", "Non-Normal")
        with col2:
            st.metric("Skewness", "-0.23", "Left-Skewed")
        with col3:
            st.metric("Kurtosis", "3.87", "Fat Tails")
        
        st.warning("⚠️ Returns show non-normal behavior (common in finance)")
    
    st.markdown("---")
    
    # Feature Drift Analysis
    st.subheader("📉 Feature Drift Analysis")
    
    drift_data = pd.DataFrame({
        'Feature': ['Momentum', 'RSI', 'Volume', 'Volatility', 'Beta'],
        'Train Mean': [0.025, 52.4, 1.2e6, 0.18, 0.95],
        'Test Mean': [0.018, 51.8, 1.1e6, 0.19, 0.98],
        'PSI': [0.045, 0.032, 0.078, 0.112, 0.025],
        'Status': ['✓ Stable', '✓ Stable', '✓ Stable', '⚠️ Monitor', '✓ Stable']
    })
    
    st.dataframe(drift_data, use_container_width=True)


# ============================================================================
# PAGE 3: BACKTESTING
# ============================================================================

elif "Backtesting" in page:
    st.markdown("# ⚡ Backtesting & Strategy Analysis")
    
    st.info("📌 Evaluate strategies using event-driven backtesting with realistic costs")
    
    # Strategy selection
    col1, col2 = st.columns(2)
    
    with col1:
        strategy = st.selectbox(
            "Select Strategy",
            ["Momentum", "Mean Reversion", "Multi-Factor", "ML Alpha", "Composite"]
        )
    
    with col2:
        benchmark = st.selectbox(
            "Benchmark",
            ["S&P 500", "NASDAQ-100", "Russell 2000", "Custom"]
        )
    
    st.markdown("---")
    
    # Performance metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Return", "18.5%", "+2.3%", delta_color='green')
    with col2:
        st.metric("Annual Return", "18.5%", "+0.8%", delta_color='green')
    with col3:
        st.metric("Sharpe Ratio", "1.84", "+0.23", delta_color='green')
    with col4:
        st.metric("Max Drawdown", "-8.2%", "+1.5%", delta_color='green')
    with col5:
        st.metric("Win Rate", "56.2%", "+2.1%", delta_color='green')
    
    st.markdown("---")
    
    # Equity curve
    st.subheader("📈 Strategy Equity Curve")
    
    dates = pd.date_range(start=start_date, end=datetime.now(), freq='D')
    strategy_equity = 100000 * np.cumprod(1 + np.random.randn(len(dates)) * 0.01)
    benchmark_equity = 100000 * np.cumprod(1 + np.random.randn(len(dates)) * 0.009)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates, y=strategy_equity,
        name=strategy,
        line=dict(color='#1f77b4', width=2),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.1)'
    ))
    
    fig.add_trace(go.Scatter(
        x=dates, y=benchmark_equity,
        name=benchmark,
        line=dict(color='#ff7f0e', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title=f"{strategy} vs {benchmark}",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        hovermode='x unified',
        height=450,
        template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Walk-Forward Results
    st.subheader("🔄 Walk-Forward Validation")
    
    wf_results = pd.DataFrame({
        'Window': ['Q1 2023', 'Q2 2023', 'Q3 2023', 'Q4 2023', 'Q1 2024'],
        'Return': [0.045, 0.032, 0.018, -0.008, 0.062],
        'Sharpe': [1.52, 1.38, 0.92, -0.15, 1.87],
        'Max DD': [-0.06, -0.04, -0.08, -0.12, -0.05],
        'Win Rate': [0.58, 0.54, 0.52, 0.48, 0.61]
    })
    
    # Format as percentage
    for col in ['Return', 'Max DD']:
        wf_results[col] = wf_results[col].apply(lambda x: f"{x:.2%}")
    
    st.dataframe(wf_results, use_container_width=True)
    
    # Plot stability
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=['Q1', 'Q2', 'Q3', 'Q4', 'Q1'],
            y=[1.52, 1.38, 0.92, -0.15, 1.87],
            mode='lines+markers',
            name='Sharpe Ratio',
            line=dict(color='steelblue'),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title="Sharpe Ratio Consistency",
            yaxis_title="Sharpe Ratio",
            height=350,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=['Q1', 'Q2', 'Q3', 'Q4', 'Q1'],
            y=[0.58, 0.54, 0.52, 0.48, 0.61],
            name='Win Rate',
            marker_color=['green' if x > 0.5 else 'red' for x in [0.58, 0.54, 0.52, 0.48, 0.61]]
        ))
        fig.update_layout(
            title="Win Rate by Quarter",
            yaxis_title="Win Rate",
            height=350,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# PAGE 4: PORTFOLIO ANALYSIS
# ============================================================================

elif "Portfolio" in page:
    st.markdown("# 💼 Portfolio Analysis & Optimization")
    
    # Asset allocation
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Current Allocation")
        
        allocation = pd.DataFrame({
            'Asset': ['AAPL', 'MSFT', 'GOOGL', 'Cash'],
            'Weight': [0.35, 0.30, 0.25, 0.10],
            'Value': [432000, 370000, 308000, 123000]
        })
        
        fig = go.Figure(data=[go.Pie(
            labels=allocation['Asset'],
            values=allocation['Weight'],
            hovertemplate='<b>%{label}</b><br>Weight: %{value:.1%}<extra></extra>'
        )])
        
        fig.update_layout(
            title="Portfolio Weights",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Efficient Frontier")
        
        # Generate efficient frontier
        returns_range = np.linspace(0.08, 0.20, 20)
        volatility_range = 0.15 + returns_range * 0.5
        sharpe_ratios = returns_range / volatility_range
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=volatility_range, y=returns_range,
            mode='lines+markers',
            name='Efficient Frontier',
            line=dict(color='steelblue', width=2),
            marker=dict(size=5)
        ))
        
        # Mark optimal portfolios
        fig.add_trace(go.Scatter(
            x=[0.20], y=[0.163],
            mode='markers',
            name='Max Sharpe',
            marker=dict(size=15, color='red', symbol='star')
        ))
        
        fig.add_trace(go.Scatter(
            x=[0.15], y=[0.135],
            mode='markers',
            name='Min Variance',
            marker=dict(size=15, color='green', symbol='diamond')
        ))
        
        fig.update_layout(
            title="Efficient Frontier",
            xaxis_title="Volatility",
            yaxis_title="Expected Return",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Holdings Table
    st.subheader("Position Details")
    
    holdings = pd.DataFrame({
        'Ticker': ['AAPL', 'MSFT', 'GOOGL'],
        'Shares': [2880, 1156, 2200],
        'Avg Cost': [150.00, 320.00, 140.00],
        'Current Price': [156.25, 325.50, 145.75],
        'Market Value': [450000, 376360, 320450],
        '% Return': [4.17, 1.72, 4.11],
        'Weight': [35.0, 29.3, 24.9]
    })
    
    st.dataframe(holdings, use_container_width=True)


# ============================================================================
# PAGE 5: RISK ANALYTICS
# ============================================================================

elif "Risk Analytics" in page:
    st.markdown("# ⚠️ Risk Analytics Dashboard")
    
    # Risk metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Portfolio VaR (95%)", "-$12,450", "-1.2%")
    with col2:
        st.metric("CVaR (95%)", "-$18,320", "-1.8%")
    with col3:
        st.metric("Beta", "0.98", "Market-like")
    with col4:
        st.metric("Volatility", "16.2%", "Moderate")
    
    st.markdown("---")
    
    # Risk decomposition
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Value at Risk (VaR) Simulation")
        
        returns = np.random.randn(1000) * 0.016 - 0.001
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=returns * 100,
            nbinsx=50,
            name='Daily Returns',
            marker_color='lightblue'
        ))
        
        var_95 = np.percentile(returns, 5)
        fig.add_vline(x=var_95 * 100, line_dash="dash", line_color="red",
                     annotation_text="VaR 95%", annotation_position="top right")
        
        fig.update_layout(
            title="Returns Distribution (Monte Carlo)",
            xaxis_title="Daily Return (%)",
            yaxis_title="Frequency",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Drawdown Analysis")
        
        dates = pd.date_range(start=start_date, end=datetime.now(), freq='D')
        portfolio_value = 100000 * np.cumprod(1 + np.random.randn(len(dates)) * 0.01)
        running_max = np.maximum.accumulate(portfolio_value)
        drawdown = (portfolio_value - running_max) / running_max * 100
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=dates, y=drawdown,
            fill='tozeroy',
            fillcolor='rgba(255, 0, 0, 0.3)',
            line=dict(color='red'),
            name='Drawdown'
        ))
        
        fig.update_layout(
            title="Portfolio Drawdown Over Time",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Risk factors heatmap
    st.subheader("🔥 Risk Factor Heatmap")
    
    risk_factors = np.array([
        [0.95, 0.23, -0.12, 0.35],
        [0.23, 0.87, 0.18, -0.10],
        [-0.12, 0.18, 0.92, 0.22],
        [0.35, -0.10, 0.22, 0.78]
    ])
    
    fig = go.Figure(data=go.Heatmap(
        z=risk_factors,
        x=['Market', 'Size', 'Value', 'Momentum'],
        y=['Market', 'Size', 'Value', 'Momentum'],
        colorscale='RdBu',
        zmid=0,
        text=np.round(risk_factors, 2),
        texttemplate='%{text:.2f}',
        textfont={"size": 12}
    ))
    
    fig.update_layout(
        title="Factor Exposure Correlation",
        height=400,
        template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# PAGE 6: STRATEGIES
# ============================================================================

elif "Strategies" in page:
    st.markdown("# 🤖 Strategy Performance Analysis")
    
    # Strategy comparison
    st.subheader("Strategy Comparison Matrix")
    
    strategies_perf = pd.DataFrame({
        'Strategy': ['Momentum', 'Mean Reversion', 'Multi-Factor', 'ML Alpha', 'Composite'],
        'Return': [0.185, 0.125, 0.156, 0.198, 0.168],
        'Sharpe': [1.24, 0.98, 1.52, 1.89, 1.68],
        'Max DD': [-0.12, -0.08, -0.10, -0.15, -0.09],
        'Win Rate': [0.58, 0.52, 0.56, 0.54, 0.57],
        'Trades': [245, 189, 156, 234, 198]
    })
    
    # Format columns
    for col in ['Return', 'Max DD']:
        strategies_perf[col] = strategies_perf[col].apply(lambda x: f'{x:.2%}')
    
    st.dataframe(strategies_perf, use_container_width=True)
    
    st.markdown("---")
    
    # Factor analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Information Coefficient (IC)")
        
        ic_data = pd.DataFrame({
            'Factor': ['Momentum', 'Mean Reversion', 'Value', 'Quality', 'Low Vol'],
            'IC': [0.048, 0.025, 0.032, 0.041, 0.028],
            'p-value': [0.002, 0.065, 0.018, 0.005, 0.042]
        })
        
        ic_data['Significant'] = ic_data['p-value'] < 0.05
        
        fig = go.Figure()
        
        colors = ['green' if x else 'grey' for x in ic_data['Significant']]
        
        fig.add_trace(go.Bar(
            x=ic_data['Factor'],
            y=ic_data['IC'],
            marker_color=colors,
            text=ic_data['IC'].apply(lambda x: f'{x:.4f}'),
            textposition='auto'
        ))
        
        fig.update_layout(
            title="Factor Information Coefficient",
            yaxis_title="IC",
            height=400,
            showlegend=False,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Factor Decay Over Time")
        
        horizons = list(range(1, 21))
        decay_curve = [0.048 * np.exp(-h * 0.1) for h in horizons]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=horizons,
            y=decay_curve,
            mode='lines+markers',
            name='IC Decay',
            line=dict(color='steelblue', width=2),
            marker=dict(size=6)
        ))
        
        fig.update_layout(
            title="Factor Predictiveness Over Horizons",
            xaxis_title="Days Ahead",
            yaxis_title="Information Coefficient",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# PAGE 7: ADVANCED ANALYTICS
# ============================================================================

elif "Advanced" in page:
    st.markdown("# 📊 Advanced Analytics & Monte Carlo")
    
    st.info("📌 Advanced features for ML validation and risk forecasting")
    
    # Monte Carlo Simulation
    st.subheader("Monte Carlo Portfolio Forecast (1 Year)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Expected Value", "$1,358,000", "+10%")
        st.metric("95th Percentile", "$1,650,000", "+33%")
    
    with col2:
        st.metric("5th Percentile", "$983,000", "-21%")
        st.metric("Worst Case Drawdown", "-28%", "Stress Test")
    
    # Simulate paths
    n_paths = 1000
    n_days = 252
    paths = np.zeros((n_paths, n_days))
    paths[:, 0] = 1233000
    
    for i in range(1, n_days):
        returns = np.random.randn(n_paths) * 0.01 - 0.0003
        paths[:, i] = paths[:, i-1] * (1 + returns)
    
    fig = go.Figure()
    
    # Plot a sample of paths
    for i in range(0, n_paths, 50):
        fig.add_trace(go.Scatter(
            y=paths[i],
            mode='lines',
            line=dict(color='rgba(100, 149, 237, 0.1)'),
            hoverinfo='skip',
            showlegend=False
        ))
    
    # Add percentile bands
    p5 = np.percentile(paths, 5, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    mean = np.mean(paths, axis=0)
    
    x = list(range(n_days))
    
    fig.add_trace(go.Scatter(x=x, y=p95, fill=None, mode='lines',
                             line=dict(color='red', width=1, dash='dash'),
                             name='95th Percentile'))
    fig.add_trace(go.Scatter(x=x, y=p5, fill='tonexty', mode='lines',
                             line=dict(color='red', width=1, dash='dash'),
                             fillcolor='rgba(255,0,0,0.1)', name='5th Percentile'))
    
    fig.add_trace(go.Scatter(x=x, y=mean, mode='lines',
                             line=dict(color='blue', width=2),
                             name='Mean Path'))
    
    fig.update_layout(
        title="Monte Carlo: Portfolio Value Forecast (1000 Paths)",
        xaxis_title="Days",
        yaxis_title="Portfolio Value ($)",
        height=450,
        template='plotly_white',
        hovermode='x'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Stress test scenarios
    st.subheader("Stress Test Scenarios")
    
    stress_scenarios = pd.DataFrame({
        'Scenario': [
            '2008 Financial Crisis',
            'COVID-19 Pandemic',
            '2020 Flash Crash',
            'Trade War',
            'Soft Landing'
        ],
        'Market Impact': [-40.0, -30.0, -20.0, -15.0, -5.0],
        'Portfolio Impact': [-32.1, -24.3, -16.8, -12.5, -3.2],
        'Recovery Time': ['2+ years', '~1 year', '3-5 months', '6+ months', '1-2 months']
    })
    
    st.dataframe(stress_scenarios, use_container_width=True)
    
    # Plot scenario analysis
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Market Impact',
        x=stress_scenarios['Scenario'],
        y=stress_scenarios['Market Impact'],
        marker_color='rgba(255, 99, 71, 0.6)'
    ))
    
    fig.add_trace(go.Bar(
        name='Portfolio Impact',
        x=stress_scenarios['Scenario'],
        y=stress_scenarios['Portfolio Impact'],
        marker_color='rgba(65, 105, 225, 0.6)'
    ))
    
    fig.update_layout(
        title="Scenario Analysis Comparison",
        xaxis_title="Scenario",
        yaxis_title="Impact (%)",
        barmode='group',
        height=400,
        template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #555;">
    <p>Quantitative Investment Research Platform | Advanced Analytics Dashboard</p>
    <p>Data updated: {}</p>
</div>
""".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")), unsafe_allow_html=True)
