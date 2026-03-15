@echo off
REM Quick start script for Quantitative Platform (Windows)

echo ==========================================
echo Quantitative Platform - Quick Start
echo ==========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    exit /b 1
)

echo Checking Python version...
python --version

REM Create virtual environment
echo Creating virtual environment...
if not exist venv (
    python -m venv venv
    echo Virtual environment created
) else (
    echo Virtual environment already exists
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
python -m pip install --upgrade pip setuptools wheel >nul 2>&1
pip install -r requirements.txt >nul 2>&1
echo Dependencies installed

REM Create directories
echo Creating required directories...
if not exist data mkdir data
if not exist logs mkdir logs
if not exist notebooks\output mkdir notebooks\output

REM Copy environment template
if not exist .env (
    echo Creating .env file...
    copy .env.example .env
    echo Please edit .env with your API keys
)

echo.
echo ==========================================
echo Setup complete!
echo ==========================================
echo.
echo Next steps:
echo 1. Edit .env file with your API keys
echo 2. Run the platform:
echo.
echo    API Server:
echo    python -m uvicorn api.strategy_api:app --reload
echo.
echo    Dashboard:
echo    streamlit run dashboard/streamlit_dashboard.py
echo.
echo    Full Demo:
echo    python main.py
echo.
echo    Docker Compose:
echo    docker-compose -f docker/docker-compose.yml up --build
echo.
