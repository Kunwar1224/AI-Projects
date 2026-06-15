# 📈 Stock Price Prediction

An AI-powered stock price prediction system using Linear Regression. Analyze historical stock data and predict future prices with interactive visualizations.

## 📸 Features

- Real-time stock data from Yahoo Finance
- Price prediction using Linear Regression
- Interactive charts and visualizations
- Moving averages analysis
- Model accuracy metrics
- Beautiful web interface

## 🚀 How It Works

1. **Data Collection**: Fetch historical stock data from Yahoo Finance
2. **Feature Engineering**: Create technical indicators (Moving Averages, Volatility, etc.)
3. **Model Training**: Train Linear Regression model on historical data
4. **Prediction**: Predict future stock prices
5. **Visualization**: Display results with interactive charts

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip
- Internet connection (for stock data)

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/AI-Projects.git
cd AI-Projects/05-stock-price-prediction
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the predictor**

**Terminal version:**
```bash
python stock_predictor.py
```

**Web version:**
```bash
python app.py
```
Then open http://localhost:5004 in your browser.

## 📁 Project Structure

```
05-stock-price-prediction/
├── stock_predictor.py    # Main prediction logic
├── app.py                # Flask web application
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Web interface
└── README.md             # This file
```

## 🧠 How It Works

### 1. Data Collection
```python
import yfinance as yf

stock = yf.Ticker('AAPL')
data = stock.history(period='2y')
```

### 2. Feature Engineering
```python
# Moving Averages
df['MA_7'] = df['Close'].rolling(window=7).mean()
df['MA_21'] = df['Close'].rolling(window=21).mean()

# Price Range
df['Price_Range'] = df['High'] - df['Low']

# Lag Features
df['Lag_1'] = df['Close'].shift(1)
df['Lag_2'] = df['Close'].shift(2)
```

### 3. Model Training
```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
```

### 4. Prediction
```python
predictions = model.predict(X_future)
```

## 📊 Features Used

| Feature | Description |
|---------|-------------|
| `Day` | Day number in sequence |
| `Open` | Opening price |
| `High` | Highest price of the day |
| `Low` | Lowest price of the day |
| `Volume` | Trading volume |
| `MA_7` | 7-day moving average |
| `MA_21` | 21-day moving average |
| `MA_50` | 50-day moving average |
| `Price_Range` | High - Low |
| `Volatility` | Price volatility |
| `Lag_1/2/3` | Previous day prices |

## 📈 Example Usage

### Popular Stocks
- **AAPL** - Apple Inc.
- **GOOGL** - Alphabet Inc.
- **MSFT** - Microsoft Corporation
- **AMZN** - Amazon.com Inc.
- **TSLA** - Tesla Inc.
- **NVDA** - NVIDIA Corporation

### Terminal Example
```
Enter stock ticker: AAPL
Fetching data for AAPL...
Loaded 504 days of data for AAPL

Training model...
Model Performance:
  RMSE: $3.45
  R2 Score: 0.9234
  Accuracy: 92.34%

Enter days to predict: 30

PREDICTIONS
2024-01-15: $185.23
2024-01-16: $186.45
...
```

## 📊 Model Metrics

- **RMSE (Root Mean Squared Error)**: Average prediction error in dollars
- **R2 Score**: How well the model fits the data (0-100%)

## ⚠️ Disclaimer

This project is for **educational purposes only**. Stock market predictions are inherently uncertain. Do not use this for actual trading decisions. Past performance does not guarantee future results.

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or pull requests.

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

---

Made with ❤️ using Python & Machine Learning
