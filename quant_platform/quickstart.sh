#!/bin/bash
# Quick start script for Quantitative Platform

set -e

echo "=========================================="
echo "Quantitative Platform - Quick Start"
echo "=========================================="
echo ""

# Color codes
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo -e "${BLUE}Checking Python version...${NC}"
python_version=$(python3 --version | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo -e "${BLUE}Creating virtual environment...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
else
    echo -e "${YELLOW}Virtual environment already exists${NC}"
fi

# Activate virtual environment
echo -e "${BLUE}Activating virtual environment...${NC}"
source venv/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${NC}"

# Install dependencies
echo -e "${BLUE}Installing dependencies...${NC}"
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
pip install -r requirements.txt > /dev/null 2>&1
echo -e "${GREEN}✓ Dependencies installed${NC}"

# Create directories
echo -e "${BLUE}Creating required directories...${NC}"
mkdir -p data logs notebooks/output
echo -e "${GREEN}✓ Directories created${NC}"

# Copy environment template
if [ ! -f ".env" ]; then
    echo -e "${BLUE}Creating .env file...${NC}"
    cp .env.example .env
    echo -e "${YELLOW}⚠ Please edit .env with your API keys${NC}"
fi

echo ""
echo -e "${GREEN}=========================================="
echo "Setup complete!"
echo "==========================================${NC}"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your API keys"
echo "2. Run the platform:"
echo ""
echo -e "${BLUE}   API Server:${NC}"
echo "   python -m uvicorn api.strategy_api:app --reload"
echo ""
echo -e "${BLUE}   Dashboard:${NC}"
echo "   streamlit run dashboard/streamlit_dashboard.py"
echo ""
echo -e "${BLUE}   Full Demo:${NC}"
echo "   python main.py"
echo ""
echo -e "${BLUE}   Docker Compose:${NC}"
echo "   docker-compose -f docker/docker-compose.yml up --build"
echo ""
