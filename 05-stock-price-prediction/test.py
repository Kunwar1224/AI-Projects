from stock_predictor import StockPredictor

predictor = StockPredictor()

print("TESTING STOCK PREDICTOR")
print("=" * 50)

print("\nFetching data for AAPL...")
predictor.fetch_stock_data('AAPL', period='1y')

print("\nTraining model...")
metrics = predictor.train_model()

print("\nPredicting next 7 days...")
future_df = predictor.predict_future(7)

print("\nPredictions:")
for _, row in future_df.iterrows():
    print(f"  {row['Date'].strftime('%Y-%m-%d')}: ${row['Predicted_Price']:.2f}")

print("\nDone!")
