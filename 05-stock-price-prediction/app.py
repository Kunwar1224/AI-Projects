from flask import Flask, render_template, request, jsonify
from stock_predictor import StockPredictor
import traceback

app = Flask(__name__)

predictors = {}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    ticker = data.get('ticker', '').strip().upper()
    days = data.get('days', 30)
    
    if not ticker:
        return jsonify({'error': 'Stock ticker required'}), 400
    
    try:
        predictor = StockPredictor()
        predictor.fetch_stock_data(ticker, period='2y')
        metrics = predictor.train_model()
        info = predictor.get_stock_info()
        
        future_df = predictor.predict_future(days)
        
        chart = predictor.create_chart()
        pred_chart = predictor.create_prediction_chart(future_df)
        
        predictions = []
        for _, row in future_df.iterrows():
            predictions.append({
                'date': row['Date'].strftime('%Y-%m-%d'),
                'price': round(row['Predicted_Price'], 2)
            })
        
        predictors[ticker] = predictor
        
        return jsonify({
            'success': True,
            'ticker': ticker,
            'info': info,
            'metrics': {
                'rmse': round(metrics['rmse'], 2),
                'r2': round(metrics['r2'] * 100, 2)
            },
            'predictions': predictions,
            'chart': chart,
            'prediction_chart': pred_chart
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/popular')
def popular():
    popular_stocks = [
        {'ticker': 'AAPL', 'name': 'Apple Inc.'},
        {'ticker': 'GOOGL', 'name': 'Alphabet Inc.'},
        {'ticker': 'MSFT', 'name': 'Microsoft Corporation'},
        {'ticker': 'AMZN', 'name': 'Amazon.com Inc.'},
        {'ticker': 'TSLA', 'name': 'Tesla Inc.'},
        {'ticker': 'META', 'name': 'Meta Platforms Inc.'},
        {'ticker': 'NVDA', 'name': 'NVIDIA Corporation'},
        {'ticker': 'NFLX', 'name': 'Netflix Inc.'}
    ]
    return jsonify({'stocks': popular_stocks})

if __name__ == '__main__':
    app.run(debug=True, port=5004)
