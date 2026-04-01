# XAUUSD AI Trading Bot

A high-efficiency quantitative AI/ML-powered forex trading bot specifically designed for XAUUSD (Gold vs USD) trading on MetaTrader 5.

## 🚀 Features

- **Advanced AI/ML Models**: XGBoost, Random Forest, Gradient Boosting, and LSTM Neural Networks
- **Comprehensive Feature Engineering**: 50+ technical indicators and advanced features
- **Real-time MT5 Integration**: Direct connection to MetaTrader 5 for live trading
- **Risk Management**: Daily risk limits, position sizing, stop-loss, and take-profit
- **Backtesting Engine**: Complete strategy testing with performance analytics
- **Demo Account Support**: Safe testing environment
- **Automated Trading**: 24/7 operation with configurable intervals

## 📋 Requirements

- Python 3.8+
- MetaTrader 5 terminal
- MT5 demo or live account
- Windows OS (for MT5 compatibility)

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd DHRUVBOT
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Configure MT5 connection**:
   - Open MetaTrader 5
   - Log in to your account (demo recommended for testing)
   - Note your login credentials

4. **Set up environment variables** (optional):
Create a `.env` file in the project root:
```env
MT5_LOGIN=your_login_number
MT5_PASSWORD=your_password
MT5_SERVER=your_broker_server
```

## ⚙️ Configuration

Edit `config.py` to customize trading parameters:

```python
# Trading Configuration
SYMBOL = "XAUUSD"
LOT_SIZE = 0.05
DAILY_RISK_LIMIT = 0.05  # 5% daily risk limit

# Risk Management
STOP_LOSS_PIPS = 50
TAKE_PROFIT_PIPS = 100

# Model Configuration
MODEL_TYPE = "xgboost"  # Options: xgboost, random_forest, lstm
PREDICTION_THRESHOLD = 0.6
```

## 🎯 Usage

### 1. Check Status
```bash
python main.py --mode status
```

### 2. Train Model
```bash
python main.py --mode train
```

### 3. Run Backtest
```bash
python main.py --mode backtest
```

### 4. Start Live Trading
```bash
python main.py --mode live
```

## 📊 Backtesting

The bot includes a comprehensive backtesting engine that provides:

- **Performance Metrics**: Win rate, profit factor, Sharpe ratio, max drawdown
- **Visual Reports**: Equity curves, P&L distributions, trade analysis
- **Detailed Reports**: Text-based performance summaries

Backtest results are saved as:
- `backtest_results.png` - Visual charts
- `backtest_report.txt` - Detailed performance report

## 🤖 AI/ML Models

### Available Models:
1. **XGBoost** (Default): Fast, accurate gradient boosting
2. **Random Forest**: Robust ensemble method
3. **Gradient Boosting**: Sequential boosting algorithm
4. **LSTM Neural Network**: Deep learning for time series

### Feature Engineering:
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, etc.
- **Price Action**: Support/resistance, candlestick patterns
- **Time Features**: Market sessions, day-of-week effects
- **Advanced Features**: Volatility measures, momentum indicators

## 🔒 Risk Management

- **Daily Risk Limit**: Maximum 5% daily loss
- **Position Sizing**: Dynamic based on confidence and account balance
- **Stop Loss**: Automatic 50-pip stop loss
- **Take Profit**: Automatic 100-pip take profit
- **Maximum Trades**: 50 trades per day limit

## 📁 Project Structure

```
DHRUVBOT/
├── config.py                 # Configuration settings
├── main.py                   # Main entry point
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── data/
│   └── data_fetcher.py      # MT5 data fetching
├── features/
│   └── feature_engineer.py  # Feature engineering
├── models/
│   └── ml_model.py          # AI/ML models
├── execution/
│   └── trading_engine.py    # MT5 trading execution
├── backtesting/
│   └── backtest_engine.py   # Backtesting engine
└── models/                  # Saved model files
```

## ⚠️ Important Notes

1. **Demo Account First**: Always test with a demo account before live trading
2. **Risk Warning**: Forex trading involves substantial risk of loss
3. **Model Training**: Train models on sufficient historical data (1+ year recommended)
4. **Market Hours**: XAUUSD trades 24/5, but liquidity varies by session
5. **Regular Monitoring**: Monitor bot performance and adjust parameters as needed

## 🔧 Troubleshooting

### Common Issues:

1. **MT5 Connection Failed**:
   - Ensure MT5 is running and logged in
   - Check login credentials in `.env` file
   - Verify broker server settings

2. **Insufficient Data**:
   - MT5 may not have enough historical data
   - Try reducing `TRAINING_DAYS` in config
   - Check internet connection

3. **Model Training Errors**:
   - Ensure all dependencies are installed
   - Check for sufficient RAM (LSTM models require more memory)
   - Try different model types

4. **Trading Errors**:
   - Verify account has sufficient balance
   - Check if XAUUSD is available for trading
   - Ensure trading is enabled in MT5

## 📈 Performance Optimization

1. **Feature Selection**: Use feature importance to remove irrelevant features
2. **Model Tuning**: Adjust hyperparameters for better performance
3. **Timeframe Selection**: Test different timeframes (M5, M15, H1)
4. **Risk Parameters**: Optimize stop-loss and take-profit levels

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational purposes. Use at your own risk.

## ⚖️ Disclaimer

This software is provided "as is" without warranty. Forex trading involves substantial risk of loss and is not suitable for all investors. Past performance does not guarantee future results. Always test thoroughly on demo accounts before live trading.

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs in `trading_bot.log`
3. Ensure all requirements are met
4. Test with demo account first

---

**Happy Trading! 🚀📈** 