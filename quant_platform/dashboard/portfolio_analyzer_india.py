"""
Portfolio Analyzer for Indian Stocks
Analyze your holdings and get buy/sell/hold recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from io import StringIO
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Indian Portfolio Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-good { color: #00AA44; font-weight: bold; }
    .metric-bad { color: #DD3333; font-weight: bold; }
    .metric-neutral { color: #888888; font-weight: bold; }
    .recommendation-buy { background-color: #E8F5E9; padding: 10px; border-radius: 5px; }
    .recommendation-sell { background-color: #FFEBEE; padding: 10px; border_radius: 5px; }
    .recommendation-hold { background-color: #FFF9E6; padding: 10px; border-radius: 5px; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_data
def fetch_nse_price(ticker, period='1y'):
    """Fetch NSE stock data from Yahoo Finance"""
    nse_ticker = f"{ticker}.NS" if not ticker.endswith('.NS') else ticker
    try:
        data = yf.download(nse_ticker, period=period, progress=False)
        if len(data) > 0:
            return data
        else:
            return None
    except:
        return None

def calculate_technical_indicators(data):
    """Calculate momentum, RSI, moving averages"""
    if data is None or len(data) < 50:
        return None
    
    close = data['Close']
    
    # Moving averages
    ma50 = close.rolling(window=50).mean()
    ma200 = close.rolling(window=200).mean()
    
    # RSI (14-period)
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    sma20 = close.rolling(window=20).mean()
    std20 = close.rolling(window=20).std()
    bb_upper = sma20 + (std20 * 2)
    bb_lower = sma20 - (std20 * 2)
    
    # Volume trend
    volume_ma = data['Volume'].rolling(window=20).mean()
    vol_trend = 'Increasing' if data['Volume'].iloc[-1] > volume_ma.iloc[-1] else 'Decreasing'
    
    # Recent price change
    price_change_5d = ((close.iloc[-1] / close.iloc[-5:].min()) - 1) * 100
    price_change_20d = ((close.iloc[-1] / close.iloc[-20:].min()) - 1) * 100
    
    # Momentum score (0-100)
    current_price = close.iloc[-1]
    dist_from_200ma = ((current_price / ma200.iloc[-1]) - 1) * 100 if ma200.iloc[-1] else 0
    dist_from_50ma = ((current_price / ma50.iloc[-1]) - 1) * 100 if ma50.iloc[-1] else 0
    
    # Momentum composite score
    momentum_score = 50
    if current_price > ma200.iloc[-1]:
        momentum_score += 15  # Above 200-day MA
    if current_price > ma50.iloc[-1]:
        momentum_score += 10  # Above 50-day MA
    if ma50.iloc[-1] > ma200.iloc[-1]:
        momentum_score += 10  # Golden cross
    
    if rsi.iloc[-1] > 60:
        momentum_score += 10  # Bullish RSI
    elif rsi.iloc[-1] < 40:
        momentum_score -= 10  # Bearish RSI
    
    if vol_trend == 'Increasing':
        momentum_score += 5
    
    momentum_score = max(0, min(100, momentum_score))
    
    return {
        'current_price': current_price,
        'ma50': ma50.iloc[-1],
        'ma200': ma200.iloc[-1],
        'rsi': rsi.iloc[-1],
        'bb_upper': bb_upper.iloc[-1],
        'bb_lower': bb_lower.iloc[-1],
        'sma20': sma20.iloc[-1],
        'volume_trend': vol_trend,
        'momentum_score': momentum_score,
        'price_change_5d': price_change_5d,
        'price_change_20d': price_change_20d,
        'dist_from_200ma': dist_from_200ma,
        'dist_from_50ma': dist_from_50ma
    }

def get_recommendation(indicators, current_return):
    """Get buy/sell/hold recommendation based on indicators"""
    if indicators is None:
        return 'INSUFFICIENT DATA', 0, []
    
    score = 50  # Start at neutral
    reasons = []
    
    # RSI signals
    if indicators['rsi'] > 70:
        score -= 15
        reasons.append(f"⚠️ Overbought (RSI={indicators['rsi']:.1f})")
    elif indicators['rsi'] < 30:
        score += 20
        reasons.append(f"✓ Oversold (RSI={indicators['rsi']:.1f})")
    elif indicators['rsi'] > 60:
        score += 8
        reasons.append(f"✓ Bullish RSI ({indicators['rsi']:.1f})")
    elif indicators['rsi'] < 40:
        score -= 8
        reasons.append(f"✗ Bearish RSI ({indicators['rsi']:.1f})")
    
    # Moving average signals
    if indicators['current_price'] > indicators['ma200']:
        score += 12
        reasons.append(f"✓ Above 200-MA (price > average)")
    else:
        score -= 12
        reasons.append(f"✗ Below 200-MA (bearish)")
    
    if indicators['ma50'] > indicators['ma200']:
        score += 10
        reasons.append(f"✓ Golden Cross (50-MA > 200-MA)")
    else:
        score -= 8
        reasons.append(f"✗ Death Cross (50-MA < 200-MA)")
    
    if indicators['current_price'] > indicators['sma20']:
        score += 5
        reasons.append(f"✓ Above 20-day average")
    
    # Price extension
    if indicators['dist_from_200ma'] > 10:
        score -= 5
        reasons.append(f"⚠️ Extended from MA ({indicators['dist_from_200ma']:.1f}%)")
    elif indicators['dist_from_200ma'] < -5:
        score += 5
        reasons.append(f"✓ Below MA, opportunity")
    
    # Volume trend
    if indicators['volume_trend'] == 'Increasing':
        score += 5
        reasons.append("✓ Volume increasing")
    else:
        score -= 3
        reasons.append("⚠️ Volume declining")
    
    # Price momentum
    if indicators['price_change_5d'] > 5:
        score -= 4
        reasons.append(f"⚠️ Extended short-term ({indicators['price_change_5d']:.1f}%)")
    elif indicators['price_change_5d'] < -3:
        score += 4
        reasons.append(f"✓ Weak short-term, opportunity")
    
    # Current returns
    if current_return > 30:
        score -= 10
        reasons.append(f"⚠️ Up {current_return:.1f}% - Consider profit taking")
    elif current_return < -15:
        score += 5
        reasons.append(f"✓ Down {current_return:.1f}% - Value play")
    
    score = max(0, min(100, score))
    
    if score >= 75:
        recommendation = '🟢 STRONG BUY'
    elif score >= 60:
        recommendation = '🟢 BUY'
    elif score >= 40:
        recommendation = '🟡 HOLD'
    elif score >= 25:
        recommendation = '🔴 SELL'
    else:
        recommendation = '🔴 STRONG SELL'
    
    return recommendation, score, reasons

def analyze_portfolio(df):
    """Comprehensive portfolio analysis"""
    results = []
    
    for idx, row in df.iterrows():
        ticker = row['Ticker']
        shares = row['Shares']
        cost_price = row['Cost_Price']
        current_price = row['Current_Price']
        
        # Fetch technical data
        data = fetch_nse_price(ticker)
        indicators = calculate_technical_indicators(data)
        
        # Calculate returns
        absolute_gain = (current_price - cost_price) * shares
        percentage_return = ((current_price - cost_price) / cost_price * 100) if cost_price > 0 else 0
        position_value = current_price * shares
        position_weight = position_value
        
        # Get recommendation
        recommendation, score, reasons = get_recommendation(indicators, percentage_return)
        
        result = {
            'Ticker': ticker,
            'Shares': shares,
            'Cost_Price': cost_price,
            'Current_Price': current_price,
            'Position_Value': position_value,
            'Gain_Loss_Rs': absolute_gain,
            'Return_Pct': percentage_return,
            'Recommendation': recommendation,
            'Score': score,
            'Reasons': reasons,
            'Indicators': indicators
        }
        
        results.append(result)
    
    return results

# ============================================================================
# MAIN APP
# ============================================================================

st.title("📊 Indian Stock Portfolio Analyzer")
st.markdown("Get professional buy/sell/hold recommendations for your holdings")

# Tabs
tab1, tab2, tab3 = st.tabs(["📤 Upload & Analyze", "📈 Portfolio View", "📋 Holdings Details"])

# ============================================================================
# TAB 1: UPLOAD & ANALYZE
# ============================================================================

with tab1:
    st.header("Step 1: Upload Your Holdings")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload CSV file with your holdings",
            type=['csv'],
            help="CSV should have columns: Ticker, Shares, Cost_Price, Current_Price"
        )
    
    with col2:
        st.markdown("### Example Format")
        example = """Ticker,Shares,Cost_Price,Current_Price
RELIANCE,50,2800,2850
TCS,20,3200,3250
INFY,30,1900,1950"""
        st.code(example)
    
    # Sample data for demo
    st.markdown("---")
    st.markdown("### Or use sample data:")
    
    if st.button("Load Sample Portfolio"):
        sample_data = {
            'Ticker': ['RELIANCE', 'TCS', 'INFY', 'WIPRO', 'HDFCBANK', 'ICICIBANK', 'BAJAJFINSV', 'LT', 'SUNPHARMA', 'TATASTEEL'],
            'Shares': [50, 20, 30, 15, 10, 25, 5, 8, 40, 100],
            'Cost_Price': [2800, 3200, 1900, 900, 1600, 1000, 1800, 2500, 800, 120],
            'Current_Price': [2850, 3250, 1950, 920, 1650, 1050, 1850, 2600, 850, 130]
        }
        uploaded_file = pd.DataFrame(sample_data)
        st.success("Sample data loaded!")
        st.dataframe(uploaded_file, use_container_width=True)
    
    # Process uploaded file
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Validate columns
            required_cols = ['Ticker', 'Shares', 'Cost_Price', 'Current_Price']
            if not all(col in df.columns for col in required_cols):
                st.error(f"❌ CSV must contain columns: {', '.join(required_cols)}")
            else:
                st.success("✅ File loaded successfully!")
                
                st.markdown("---")
                st.header("Step 2: Click 'Analyze' to Get Recommendations")
                
                if st.button("🔍 Analyze Portfolio", key="analyze_btn", use_container_width=True):
                    with st.spinner("Analyzing your portfolio... This may take a minute"):
                        analysis_results = analyze_portfolio(df)
                        
                        # Store results in session state
                        st.session_state.analysis_results = analysis_results
                        st.session_state.portfolio_df = df
                        st.success("✅ Analysis complete!")
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
    
    # Display analysis if available
    if 'analysis_results' in st.session_state:
        st.markdown("---")
        st.header("📊 Quick Summary")
        
        results = st.session_state.analysis_results
        portfolio_df = st.session_state.portfolio_df
        
        # Overall portfolio metrics
        total_value = sum([r['Position_Value'] for r in results])
        total_cost = sum([port['Cost_Price'] * port['Shares'] for idx, port in portfolio_df.iterrows()])
        overall_gain = total_value - total_cost
        overall_return = (overall_gain / total_cost * 100) if total_cost > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Portfolio Value", f"₹{total_value:,.0f}", f"₹{overall_gain:,.0f}")
        with col2:
            st.metric("Overall Return", f"{overall_return:.2f}%", f"₹{overall_gain:,.0f}")
        with col3:
            buy_count = sum(1 for r in results if 'BUY' in r['Recommendation'])
            st.metric("Buy Signals", buy_count)
        with col4:
            sell_count = sum(1 for r in results if 'SELL' in r['Recommendation'])
            st.metric("Sell Signals", sell_count)
        
        st.markdown("---")
        st.subheader("🎯 Top Recommendations")
        
        # Sort by score
        sorted_results = sorted(results, key=lambda x: x['Score'], reverse=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🟢 Top Buy Candidates")
            buy_results = [r for r in sorted_results if 'BUY' in r['Recommendation']][:3]
            
            for result in buy_results:
                with st.container():
                    st.markdown(f"**{result['Ticker']}** - Score: {result['Score']:.0f}/100")
                    st.caption(f"Price: ₹{result['Current_Price']:.0f} | Return: {result['Return_Pct']:.2f}%")
                    
                    # Show reasons
                    for reason in result['Reasons'][:2]:
                        st.caption(reason)
                    st.divider()
        
        with col2:
            st.markdown("### 🔴 Top Sell Candidates")
            sell_results = sorted_results[-3:]
            sell_results.reverse()
            
            for result in sell_results:
                if 'SELL' in result['Recommendation']:
                    with st.container():
                        st.markdown(f"**{result['Ticker']}** - Score: {result['Score']:.0f}/100")
                        st.caption(f"Price: ₹{result['Current_Price']:.0f} | Return: {result['Return_Pct']:.2f}%")
                        
                        # Show reasons
                        for reason in result['Reasons'][:2]:
                            st.caption(reason)
                        st.divider()

# ============================================================================
# TAB 2: PORTFOLIO VIEW
# ============================================================================

with tab2:
    if 'analysis_results' in st.session_state:
        st.header("📈 Portfolio Overview")
        
        results = st.session_state.analysis_results
        portfolio_df = st.session_state.portfolio_df
        
        # Create visualization dataframe
        viz_data = []
        for result in results:
            viz_data.append({
                'Ticker': result['Ticker'],
                'Value': result['Position_Value'],
                'Return %': result['Return_Pct'],
                'Score': result['Score']
            })
        
        viz_df = pd.DataFrame(viz_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Portfolio Allocation")
            fig = px.pie(
                viz_df,
                values='Value',
                names='Ticker',
                hole=0.4
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Stock Performance")
            fig = px.bar(
                viz_df.sort_values('Return %'),
                x='Return %',
                y='Ticker',
                color='Return %',
                color_continuous_scale=['red', 'white', 'green'],
                labels={'Return %': 'Return %', 'Ticker': 'Stock'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.subheader("Recommendation Scores")
        
        score_df = pd.DataFrame([
            {'Ticker': r['Ticker'], 'Score': r['Score']} 
            for r in results
        ]).sort_values('Score', ascending=False)
        
        fig = px.bar(
            score_df,
            x='Score',
            y='Ticker',
            color='Score',
            color_continuous_scale=['red', 'yellow', 'green'],
            range_color=[0, 100]
        )
        fig.add_vline(x=50, line_dash="dash", line_color="gray")
        fig.add_vline(x=75, line_dash="dash", line_color="green")
        fig.add_vline(x=25, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("👈 Upload and analyze your portfolio first!")

# ============================================================================
# TAB 3: DETAILED RESULTS
# ============================================================================

with tab3:
    if 'analysis_results' in st.session_state:
        st.header("📋 Detailed Analysis")
        
        results = st.session_state.analysis_results
        
        # Create results table
        table_data = []
        for result in results:
            table_data.append({
                'Ticker': result['Ticker'],
                'Shares': result['Shares'],
                'Cost': f"₹{result['Cost_Price']:.0f}",
                'Current': f"₹{result['Current_Price']:.0f}",
                'Value': f"₹{result['Position_Value']:,.0f}",
                'Gain/Loss': f"₹{result['Gain_Loss_Rs']:,.0f}",
                'Return %': f"{result['Return_Pct']:.2f}%",
                'Recommendation': result['Recommendation'],
                'Score': f"{result['Score']:.0f}/100"
            })
        
        results_table = pd.DataFrame(table_data)
        st.dataframe(results_table, use_container_width=True)
        
        st.markdown("---")
        st.subheader("📊 Detailed Signals by Stock")
        
        for result in sorted(results, key=lambda x: x['Score'], reverse=True):
            with st.expander(f"**{result['Ticker']}** - {result['Recommendation']} (Score: {result['Score']:.0f}/100)"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Current Price", f"₹{result['Current_Price']:.0f}")
                    st.metric("Current Return", f"{result['Return_Pct']:.2f}%")
                    
                    if result['Indicators']:
                        st.metric("RSI", f"{result['Indicators']['rsi']:.1f}")
                        st.metric("Momentum Score", f"{result['Indicators']['momentum_score']:.0f}/100")
                
                with col2:
                    if result['Indicators']:
                        st.metric("Price vs 200-MA", f"{result['Indicators']['dist_from_200ma']:.1f}%")
                        st.metric("Price vs 50-MA", f"{result['Indicators']['dist_from_50ma']:.1f}%")
                        st.metric("Volume Trend", result['Indicators']['volume_trend'])
                
                st.markdown("**Analysis Reasons:**")
                for reason in result['Reasons']:
                    st.write(f"• {reason}")
    else:
        st.info("👈 Upload and analyze your portfolio first!")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
## 📚 How to Use

1. **Upload CSV**: Your holdings with Ticker, Shares, Cost_Price, Current_Price
2. **Click Analyze**: System fetches live prices and technical indicators
3. **Review Results**: Get buy/sell/hold recommendations with detailed reasoning
4. **Take Action**: Make informed decisions about your portfolio

## ⚠️ Disclaimer
These are **suggestions only**. Always do your own research and consult financial advisors before trading.

**Data Source**: Yahoo Finance | **Indian Tickers**: Use standard NSE symbols (e.g., RELIANCE, TCS, INFY)
""")
