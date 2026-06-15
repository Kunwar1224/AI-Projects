import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os
from datetime import datetime, timedelta
import base64
from io import BytesIO

class StockPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.stock_data = None
        self.ticker = None
        
    def fetch_stock_data(self, ticker, period='2y'):
        self.ticker = ticker.upper()
        stock = yf.Ticker(self.ticker)
        self.stock_data = stock.history(period=period)
        
        if self.stock_data.empty:
            raise ValueError(f"No data found for ticker: {self.ticker}")
        
        print(f"Loaded {len(self.stock_data)} days of data for {self.ticker}")
        return self.stock_data
    
    def prepare_features(self):
        df = self.stock_data.copy()
        
        df['Day'] = range(len(df))
        df['MA_7'] = df['Close'].rolling(window=7).mean()
        df['MA_21'] = df['Close'].rolling(window=21).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        df['Price_Range'] = df['High'] - df['Low']
        df['Volatility'] = df['Close'].pct_change().rolling(window=7).std()
        
        df['Lag_1'] = df['Close'].shift(1)
        df['Lag_2'] = df['Close'].shift(2)
        df['Lag_3'] = df['Close'].shift(3)
        
        df = df.dropna()
        
        features = ['Day', 'Open', 'High', 'Low', 'Volume', 'MA_7', 'MA_21', 'MA_50', 
                    'Price_Range', 'Volatility', 'Lag_1', 'Lag_2', 'Lag_3']
        
        X = df[features]
        y = df['Close']
        
        return X, y, df
    
    def train_model(self):
        X, y, df = self.prepare_features()
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        
        self.model = LinearRegression()
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nModel Performance:")
        print(f"  RMSE: ${rmse:.2f}")
        print(f"  R2 Score: {r2:.4f}")
        print(f"  Accuracy: {r2*100:.2f}%")
        
        return {
            'rmse': rmse,
            'r2': r2,
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
    
    def predict_future(self, days=30):
        if self.model is None:
            raise Exception("Model not trained yet!")
        
        df = self.stock_data.copy()
        
        predictions = []
        last_features = self.prepare_features()[0].iloc[-1:].copy()
        
        for i in range(days):
            pred = self.model.predict(last_features)[0]
            predictions.append(pred)
            
            new_row = last_features.iloc[0].copy()
            new_row['Day'] += 1
            new_row['Lag_3'] = new_row['Lag_2']
            new_row['Lag_2'] = new_row['Lag_1']
            new_row['Lag_1'] = pred
            new_row['MA_7'] = (new_row['MA_7'] * 6 + pred) / 7
            new_row['MA_21'] = (new_row['MA_20'] * 20 + pred) / 21 if 'MA_20' in new_row else pred
            
            last_features = pd.DataFrame([new_row])
        
        last_date = self.stock_data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)
        
        return pd.DataFrame({'Date': future_dates, 'Predicted_Price': predictions})
    
    def create_chart(self):
        X, y, df = self.prepare_features()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{self.ticker} Stock Analysis', fontsize=16, fontweight='bold')
        
        axes[0, 0].plot(df.index, df['Close'], label='Close Price', color='#667eea', linewidth=2)
        axes[0, 0].plot(df.index, df['MA_7'], label='7-Day MA', color='#e94560', linewidth=1, alpha=0.7)
        axes[0, 0].plot(df.index, df['MA_21'], label='21-Day MA', color='#38ef7d', linewidth=1, alpha=0.7)
        axes[0, 0].set_title('Price History with Moving Averages')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].bar(df.index, df['Volume'], color='#667eea', alpha=0.7, width=1)
        axes[0, 1].set_title('Trading Volume')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Volume')
        axes[0, 1].grid(True, alpha=0.3)
        
        y_pred = self.model.predict(X)
        axes[1, 0].scatter(y, y_pred, alpha=0.5, color='#667eea', s=20)
        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        axes[1, 0].set_title('Actual vs Predicted Prices')
        axes[1, 0].set_xlabel('Actual Price ($)')
        axes[1, 0].set_ylabel('Predicted Price ($)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        residuals = y - y_pred
        axes[1, 1].hist(residuals, bins=30, color='#667eea', alpha=0.7, edgecolor='white')
        axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_title('Prediction Residuals')
        axes[1, 1].set_xlabel('Residual ($)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        chart_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()
        
        return chart_base64
    
    def create_prediction_chart(self, future_df):
        fig, ax = plt.subplots(figsize=(12, 6))
        
        historical_dates = self.stock_data.index[-30:]
        historical_prices = self.stock_data['Close'][-30:]
        
        ax.plot(historical_dates, historical_prices, label='Historical', color='#667eea', linewidth=2)
        ax.plot(future_df['Date'], future_df['Predicted_Price'], label='Predicted', color='#e94560', 
                linewidth=2, linestyle='--', marker='o', markersize=4)
        
        ax.axvline(x=self.stock_data.index[-1], color='gray', linestyle=':', alpha=0.7, label='Today')
        
        ax.fill_between(future_df['Date'], 
                       future_df['Predicted_Price'] * 0.95, 
                       future_df['Predicted_Price'] * 1.05, 
                       alpha=0.2, color='#e94560', label='±5% Confidence')
        
        ax.set_title(f'{self.ticker} Price Prediction', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        chart_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        plt.close()
        
        return chart_base64
    
    def get_stock_info(self):
        stock = yf.Ticker(self.ticker)
        info = stock.info
        
        return {
            'name': info.get('longName', self.ticker),
            'current_price': info.get('currentPrice', info.get('regularMarketPrice', 'N/A')),
            'market_cap': info.get('marketCap', 'N/A'),
            'pe_ratio': info.get('trailingPE', 'N/A'),
            '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
            '52_week_low': info.get('fiftyTwoWeekLow', 'N/A')
        }
    
    def save_model(self, filepath='stock_model.pkl'):
        model_data = {
            'model': self.model,
            'ticker': self.ticker,
            'stock_data': self.stock_data
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='stock_model.pkl'):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.model = model_data['model']
        self.ticker = model_data['ticker']
        self.stock_data = model_data['stock_data']
        print(f"Model loaded from {filepath}")

def main():
    predictor = StockPredictor()
    
    print("\n" + "="*50)
    print("STOCK PRICE PREDICTION")
    print("="*50)
    
    ticker = input("Enter stock ticker (e.g., AAPL, GOOGL, MSFT): ").strip()
    
    if not ticker:
        ticker = "AAPL"
        print(f"Using default: {ticker}")
    
    try:
        print(f"\nFetching data for {ticker}...")
        predictor.fetch_stock_data(ticker)
        
        print("\nTraining model...")
        metrics = predictor.train_model()
        
        print("\nGenerating charts...")
        chart = predictor.create_chart()
        
        days = int(input("\nEnter days to predict (default 30): ").strip() or "30")
        future_df = predictor.predict_future(days)
        pred_chart = predictor.create_prediction_chart(future_df)
        
        info = predictor.get_stock_info()
        
        print("\n" + "="*50)
        print(f"STOCK INFORMATION: {info['name']}")
        print("="*50)
        print(f"  Current Price: ${info['current_price']}")
        print(f"  Market Cap: {info['market_cap']}")
        print(f"  P/E Ratio: {info['pe_ratio']}")
        print(f"  52-Week High: ${info['52_week_high']}")
        print(f"  52-Week Low: ${info['52_week_low']}")
        
        print("\n" + "="*50)
        print("PREDICTIONS")
        print("="*50)
        for _, row in future_df.head(10).iterrows():
            print(f"  {row['Date'].strftime('%Y-%m-%d')}: ${row['Predicted_Price']:.2f}")
        
        print(f"\n... and {len(future_df)-10} more days")
        
        predictor.save_model()
        
        print("\nCharts saved as PNG files!")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
