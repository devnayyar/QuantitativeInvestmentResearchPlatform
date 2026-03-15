# Quantitative Investment Research & Portfolio Management Platform

A comprehensive, production-grade platform for quantitative investment research, strategy development, backtesting, and portfolio management.

## 🎯 Overview

This platform simulates institutional quantitative research tools used by hedge funds and asset managers. It provides a complete ecosystem for:

- **Data Pipeline**: Ingesting and cleaning market and macroeconomic data
- **Feature Engineering**: Creating technical and fundamental indicators
- **Factor Models**: CAPM, Fama-French 3-Factor, Fama-French 5-Factor analysis
- **Strategy Engine**: Building and combining multiple trading strategies
- **Backtesting**: Realistic backtests with transaction costs and slippage
- **Portfolio Optimization**: Mean-variance, risk parity, Black-Litterman models
- **Risk Analytics**: VaR, CVaR, drawdown analysis, stress testing
- **ML Alpha**: XGBoost, LightGBM, LSTM models for return prediction
- **APIs**: REST endpoints for programmatic access
- **Dashboard**: Interactive Streamlit web interface
- **Deployment**: Docker containerization and cloud-ready architecture

## 📋 Requirements

- Python 3.10+
- pip or conda
- Docker (optional, for containerization)

## 🚀 Quick Start

### Installation

1. **Clone or create the project directory**

```bash
cd quant_platform
```

2. **Create a virtual environment**

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n quant python=3.10
conda activate quant
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

### Running the Platform

#### Option 1: Local Execution

**Start the API Server**
```bash
python -m uvicorn api.strategy_api:app --reload --port 8000
```
API will be available at http://localhost:8000

**API Documentation (Swagger UI)**
- http://localhost:8000/docs
- http://localhost:8000/redoc

**Start the Dashboard**
```bash
cd quant_platform
streamlit run dashboard/streamlit_dashboard.py
```
Dashboard will be available at http://localhost:8501

#### Option 2: Docker Compose

```bash
# Build and start all services
docker-compose -f docker/docker-compose.yml up --build

# Services:
# - API: http://localhost:8000
# - Dashboard: http://localhost:8501
# - Database: localhost:5432
# - Jupyter: http://localhost:8888
```

Stop services:
```bash
docker-compose -f docker/docker-compose.yml down
```

## 📦 Project Structure

```
quant_platform/
├── data_pipeline/                 # Data ingestion and cleaning
│   ├── market_data_ingestion.py   # Stock/ETF price data
│   ├── macro_data_ingestion.py    # Economic indicators
│   ├── data_cleaning.py            # Validation and cleaning
│   └── airflow_dag.py              # DAG template for Airflow
│
├── feature_engineering/            # Feature creation
│   └── technical_indicators.py     # Technical and fundamental features
│
├── factor_models/                  # Factor analysis
│   └── capm_model.py               # CAPM, Fama-French models
│
├── strategy_engine/                # Trading strategies
│   └── strategy_interface.py       # Strategy implementations
│
├── backtesting_engine/             # Backtesting framework
│   └── backtester.py               # Backtester with realistic costs
│
├── portfolio_optimization/         # Portfolio construction
│   └── mean_variance.py            # Optimization algorithms
│
├── risk_analytics/                 # Risk measurement
│   └── var_model.py                # Risk models
│
├── ml_alpha_engine/                # ML models
│   └── alpha_models.py             # XGBoost, LightGBM, LSTM
│
├── api/                            # REST API
│   └── strategy_api.py             # FastAPI endpoints
│
├── dashboard/                      # Web interface
│   └── streamlit_dashboard.py      # Streamlit app
│
├── configs/                        # Configuration files
│   ├── config.yaml                 # Platform config
│   └── strategy_config.yaml        # Strategy parameters
│
├── docker/                         # Containerization
│   ├── Dockerfile                  # Docker image
│   └── docker-compose.yml          # Multi-container setup
│
├── notebooks/                      # Research notebooks
│   ├── factor_research.ipynb       # Factor analysis
│   └── strategy_research.ipynb     # Strategy development
│
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🔧 Key Modules

### 1. Data Pipeline (`data_pipeline/`)

**Market Data Ingestion**
```python
from data_pipeline.market_data_ingestion import MarketDataIngestion

ingestion = MarketDataIngestion()
data = ingestion.fetch_stock_data(['AAPL', 'MSFT'], '2023-01-01')
ingestion.save_to_database(data)
```

**Macro Data Ingestion**
```python
from data_pipeline.macro_data_ingestion import MacroDataIngestion

macro = MacroDataIngestion()
macro.create_sample_macro_data()
vix = macro.get_macro_data('VIX')
```

### 2. Feature Engineering (`feature_engineering/`)

**Technical Indicators**
```python
from feature_engineering.technical_indicators import FeatureEngineer

engineer = FeatureEngineer()
features = engineer.create_all_features(data)
```

### 3. Factor Models (`factor_models/`)

**CAPM Analysis**
```python
from factor_models.capm_model import CAPM

beta, alpha = CAPM.calculate_beta(returns, market_returns)
expected_return = CAPM.expected_return(beta, market_return, risk_free_rate)
```

### 4. Strategy Engine (`strategy_engine/`)

**Building Strategies**
```python
from strategy_engine.strategy_interface import MomentumStrategy, MeanReversionStrategy

momentum = MomentumStrategy(fast_period=20, slow_period=50)
signals = momentum.generate_signals(data)
```

### 5. Backtesting (`backtesting_engine/`)

**Running Backtests**
```python
from backtesting_engine.backtester import Backtester

backtester = Backtester(initial_capital=100000, commission=0.001)
metrics = backtester.backtest(data, signals)
print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
```

### 6. Portfolio Optimization (`portfolio_optimization/`)

**Mean-Variance Optimization**
```python
from portfolio_optimization.mean_variance import MeanVarianceOptimizer

optimizer = MeanVarianceOptimizer(returns)
max_sharpe = optimizer.max_sharpe_portfolio()
frontier = optimizer.efficient_frontier(num_portfolios=100)
```

### 7. Risk Analytics (`risk_analytics/`)

**Risk Measurement**
```python
from risk_analytics.var_model import VaRModel, CVaRModel
from risk_analytics.var_model import DrawdownAnalysis

var_95 = VaRModel.historical_var(returns, 0.95)
cvar = CVaRModel.expected_shortfall(returns, 0.95)
max_dd = DrawdownAnalysis.maximum_drawdown(portfolio_values)
```

### 8. ML Alpha Engine (`ml_alpha_engine/`)

**Training ML Models**
```python
from ml_alpha_engine.alpha_models import XGBoostAlpha

model = XGBoostAlpha()
metrics = model.train(X_train, y_train)
predictions = model.predict(X_test)
```

### 9. REST API (`api/`)

**API Endpoints**

- `GET /health` - Health check
- `POST /backtest` - Run strategy backtest
- `POST /signals` - Generate trading signals
- `POST /portfolio/optimize` - Optimize portfolio allocation
- `POST /risk/var` - Calculate Value at Risk
- `GET /data/price/{ticker}` - Get price data
- `GET /strategies` - List available strategies

**Example API Call**
```bash
curl -X POST "http://localhost:8000/backtest" \
  -H "Content-Type: application/json" \
  -d '{
    "strategy_name": "Momentum",
    "ticker": "AAPL",
    "start_date": "2023-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000
  }'
```

### 10. Dashboard (`dashboard/`)

Interactive web interface with:
- Portfolio performance tracking
- Strategy backtesting interface
- Portfolio analysis and optimization
- Risk analytics visualizations
- Real-time strategy signals

## 📊 Example Workflows

### Workflow 1: Testing a Momentum Strategy

```python
from data_pipeline.market_data_ingestion import MarketDataIngestion
from feature_engineering.technical_indicators import FeatureEngineer
from strategy_engine.strategy_interface import MomentumStrategy
from backtesting_engine.backtester import Backtester

# 1. Fetch data
ingestion = MarketDataIngestion()
data = ingestion.fetch_stock_data(['AAPL'], '2023-01-01', '2024-01-01')
data = ingestion.cleanup_data(data)

# 2. Create features
engineer = FeatureEngineer()
features = engineer.create_all_features(data)
data = data.join(features)

# 3. Generate signals
strategy = MomentumStrategy()
signals = strategy.generate_signals(data)

# 4. Run backtest
backtester = Backtester(initial_capital=100000)
results = backtester.backtest(data, signals)

print(f"Return: {results['total_return']:.2%}")
print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
```

### Workflow 2: Portfolio Optimization

```python
from data_pipeline.market_data_ingestion import MarketDataIngestion
from portfolio_optimization.mean_variance import MeanVarianceOptimizer

# 1. Fetch historical returns
ingestion = MarketDataIngestion()
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
data = ingestion.fetch_stock_data(tickers, '2020-01-01', '2024-01-01')

# Calculate returns
returns = data.pivot_table(values='close', index='date', columns='ticker').pct_change()

# 2. Optimize
optimizer = MeanVarianceOptimizer(returns)
max_sharpe = optimizer.max_sharpe_portfolio()

print(f"Optimal Weights: {dict(zip(tickers, max_sharpe['weights']))}")
print(f"Expected Return: {max_sharpe['return']:.2%}")
print(f"Volatility: {max_sharpe['volatility']:.2%}")
```

## 🧪 Testing

Run tests:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=quant_platform tests/
```

## 📚 Key Concepts

### CAPM (Capital Asset Pricing Model)
```
Expected Return = Rf + β(Rm - Rf)
```
- Rf: Risk-free rate
- β: Beta (systematic risk)
- Rm: Market return

### Fama-French Models
**3-Factor:**
```
Return = Rf + βm(Rm-Rf) + βs(SMB) + βv(HML) + ε
```

**5-Factor:**
```
Return = Rf + βm(Rm-Rf) + βs(SMB) + βv(HML) + βp(RMW) + βi(CMA) + ε
```

### Portfolio Optimization
- **Mean-Variance**: Minimize variance for target return
- **Risk Parity**: Equal risk contribution per asset
- **Black-Litterman**: Blend market equilibrium with investor views

### Risk Metrics
- **VaR (Value at Risk)**: Maximum loss at confidence level
- **CVaR (Conditional VaR)**: Average loss beyond VaR
- **Sharpe Ratio**: Return per unit of risk
- **Sortino Ratio**: Return per unit of downside risk
- **Maximum Drawdown**: Peak-to-trough decline

## 🔌 API Integration

### Yahoo Finance
```python
import yfinance as yf
data = yf.download('AAPL', start='2023-01-01', end='2024-01-01')
```

### FRED (Federal Reserve Data)
```bash
pip install fredapi
# Get API key from https://fred.stlouisfed.org/
```

### Alpha Vantage
```bash
pip install alpha-vantage
# Get API key from https://www.alphavantage.co/
```

## 🐳 Docker Deployment

**Build Docker image:**
```bash
docker build -t quant-platform -f docker/Dockerfile .
```

**Run single container:**
```bash
docker run -p 8000:8000 -p 8501:8501 quant-platform
```

**Production deployment with docker-compose:**
```bash
docker-compose -f docker/docker-compose.yml up -d
```

## 🌐 Environment Variables

Create `.env` file:
```bash
FRED_API_KEY=your_fred_api_key
ALPHA_VANTAGE_KEY=your_alpha_vantage_key
DB_PASSWORD=your_db_password
ENVIRONMENT=development  # or production
```

## 📖 Configuration

Edit `configs/config.yaml` for platform settings:
- Database configuration
- Data pipeline parameters
- Backtesting defaults
- Risk analytics thresholds
- ML model hyperparameters

Edit `configs/strategy_config.yaml` for strategy parameters

## 🔍 Monitoring & Logging

Logs are stored in `logs/` directory.

Configure logging in `configs/config.yaml`:
```yaml
logging:
  level: INFO
  log_file: logs/quant_platform.log
```

## 🚀 Advanced Features

### Data Pipeline Automation
Configure Airflow DAG in `data_pipeline/airflow_dag.py` for automated data ingestion

### Custom Strategies
Extend `BaseStrategy` class to create custom trading strategies

### ML Model Ensemble
Combine multiple ML models for improved alpha prediction

### Real-time Signals
Use WebSocket connections in FastAPI for real-time signal delivery

## 📊 Financial Concepts Implemented

- ✅ Technical Analysis (20+ indicators)
- ✅ Fundamental Analysis
- ✅ Factor Models (CAPM, Fama-French)
- ✅ Portfolio Theory
- ✅ Risk Management
- ✅ Machine Learning
- ✅ Strategy Backtesting
- ✅ Performance Attribution
- ✅ Stress Testing

## 🤝 Contributing

Contributions welcome! Please follow:
1. PEP 8 code style
2. Comprehensive docstrings
3. Unit tests for new functionality

## 📄 License

MIT License - see LICENSE file for details

## 🙋 Support

For issues or questions:
1. Check existing documentation
2. Review code docstrings
3. Check example notebooks
4. Create an issue with detailed description

## 🔗 References

- [Efficient Frontier](https://en.wikipedia.org/wiki/Efficient_frontier)
- [Fama-French Factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- [Modern Portfolio Theory](https://en.wikipedia.org/wiki/Modern_portfolio_theory)
- [Value at Risk](https://en.wikipedia.org/wiki/Value_at_risk)

## 📝 Roadmap

- [ ] Real-time data streaming
- [ ] Options analytics
- [ ] Cryptocurrency support
- [ ] Multi-strategy management
- [ ] Collaborative research features
- [ ] Advanced ML models (Transformers)
- [ ] Execution algorithms
- [ ] Market microstructure analysis

---
