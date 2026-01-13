#!/usr/bin/env python3
"""
Stock Analysis and Forecasting Module

This module provides stock price analysis and forecasting using three different ML approaches:
1. Random Forest (ML model with lag features)
2. Prophet (Statistical model from Meta)
3. LSTM (Neural network model)

Usage:
    python stock_analyzer.py <ticker> <investment_amount> <user_id>
    
Example:
    python stock_analyzer.py AAPL 1000 user123
"""

import os
import sys
import json
import warnings
import datetime
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from scipy.signal import argrelextrema

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings('ignore')

FORECAST_DAYS = 30
HISTORY_YEARS = 2
HISTORY_DISPLAY_DAYS = 90
TEST_SIZE = 30

def load_stock_data(ticker: str) -> pd.DataFrame:
    """Load stock data from Yahoo Finance for the last 2 years."""
    end_date = datetime.datetime.now()
    start_date = end_date - datetime.timedelta(days=HISTORY_YEARS * 365)
    
    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date, end=end_date)
    
    if df.empty or len(df) < 100:
        raise ValueError(f"Insufficient data for ticker {ticker}. Please check if the ticker is valid.")
    
    df = df[['Close']].copy()
    df.columns = ['close']
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.reset_index()
    df.columns = ['date', 'close']
    
    return df


def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lag features for Random Forest model."""
    data = df.copy()
    
    data['lag_1'] = data['close'].shift(1)
    data['lag_7'] = data['close'].shift(7)
    data['lag_14'] = data['close'].shift(14)
    data['lag_30'] = data['close'].shift(30)
    
    data['ma_7'] = data['close'].rolling(window=7).mean()
    data['ma_14'] = data['close'].rolling(window=14).mean()
    data['ma_30'] = data['close'].rolling(window=30).mean()
    
    data['volatility_7'] = data['close'].rolling(window=7).std()
    data['volatility_14'] = data['close'].rolling(window=14).std()
    
    data['day_of_week'] = data['date'].dt.dayofweek
    data['month'] = data['date'].dt.month
    
    data = data.dropna()
    
    return data


def train_random_forest(df: pd.DataFrame) -> tuple:
    """Train Random Forest model and return predictions + MAPE."""
    data = create_lag_features(df)
    
    feature_cols = ['lag_1', 'lag_7', 'lag_14', 'lag_30', 'ma_7', 'ma_14', 'ma_30', 
                   'volatility_7', 'volatility_14', 'day_of_week', 'month']
    
    train_data = data.iloc[:-TEST_SIZE]
    test_data = data.iloc[-TEST_SIZE:]
    
    X_train = train_data[feature_cols]
    y_train = train_data['close']
    X_test = test_data[feature_cols]
    y_test = test_data['close']
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    test_pred = model.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, test_pred) * 100
    
    last_data = data.iloc[-1:].copy()
    forecast = []
    
    for i in range(FORECAST_DAYS):
        features = last_data[feature_cols].values
        pred = model.predict(features)[0]
        forecast.append(pred)
        
        new_row = last_data.copy()
        new_row['date'] = last_data['date'].values[0] + pd.Timedelta(days=1)
        new_row['close'] = pred
        new_row['lag_1'] = last_data['close'].values[0]
        new_row['lag_7'] = last_data['lag_1'].values[0] if i < 6 else forecast[-7] if len(forecast) >= 7 else last_data['lag_7'].values[0]
        new_row['lag_14'] = last_data['lag_7'].values[0] if i < 13 else forecast[-14] if len(forecast) >= 14 else last_data['lag_14'].values[0]
        new_row['lag_30'] = last_data['lag_14'].values[0] if i < 29 else forecast[-30] if len(forecast) >= 30 else last_data['lag_30'].values[0]
        
        recent_7 = forecast[-7:] if len(forecast) >= 7 else list(data['close'].values[-7+len(forecast):]) + forecast
        recent_14 = forecast[-14:] if len(forecast) >= 14 else list(data['close'].values[-14+len(forecast):]) + forecast
        recent_30 = forecast[-30:] if len(forecast) >= 30 else list(data['close'].values[-30+len(forecast):]) + forecast
        
        new_row['ma_7'] = np.mean(recent_7[-7:])
        new_row['ma_14'] = np.mean(recent_14[-14:])
        new_row['ma_30'] = np.mean(recent_30[-30:])
        new_row['volatility_7'] = np.std(recent_7[-7:])
        new_row['volatility_14'] = np.std(recent_14[-14:])
        new_row['day_of_week'] = new_row['date'].dt.dayofweek.values[0]
        new_row['month'] = new_row['date'].dt.month.values[0]
        
        last_data = new_row
    
    return np.array(forecast), mape, model


def train_prophet(df: pd.DataFrame) -> tuple:
    """Train Prophet model and return predictions + MAPE."""
    from prophet import Prophet
    
    prophet_df = df[['date', 'close']].copy()
    prophet_df.columns = ['ds', 'y']
    
    train_df = prophet_df.iloc[:-TEST_SIZE]
    test_df = prophet_df.iloc[-TEST_SIZE:]
    
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05
    )
    model.fit(train_df)
    
    test_forecast = model.predict(test_df[['ds']])
    test_pred = test_forecast['yhat'].values
    y_test = test_df['y'].values
    mape = mean_absolute_percentage_error(y_test, test_pred) * 100
    
    last_date = prophet_df['ds'].max()
    future_dates = pd.DataFrame({
        'ds': pd.date_range(start=last_date + pd.Timedelta(days=1), periods=FORECAST_DAYS)
    })
    
    forecast = model.predict(future_dates)
    predictions = forecast['yhat'].values
    
    return predictions, mape, model


def train_lstm(df: pd.DataFrame) -> tuple:
    """Train LSTM model and return predictions + MAPE."""
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    
    data = df['close'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    sequence_length = 60
    
    X, y = [], []
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    
    train_size = len(X) - TEST_SIZE
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0, callbacks=[early_stop])
    
    test_pred_scaled = model.predict(X_test, verbose=0)
    test_pred = scaler.inverse_transform(test_pred_scaled).flatten()
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    mape = mean_absolute_percentage_error(y_test_actual, test_pred) * 100
    
    last_sequence = scaled_data[-sequence_length:].reshape(1, sequence_length, 1)
    forecast = []
    
    for _ in range(FORECAST_DAYS):
        pred_scaled = model.predict(last_sequence, verbose=0)[0, 0]
        forecast.append(pred_scaled)
        
        new_sequence = np.roll(last_sequence[0, :, 0], -1)
        new_sequence[-1] = pred_scaled
        last_sequence = new_sequence.reshape(1, sequence_length, 1)
    
    forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1)).flatten()
    
    return forecast, mape, model


def select_best_model(df: pd.DataFrame) -> tuple:
    """Train all three models and select the best one based on MAPE."""
    results = {}
    
    print("Training Random Forest model...")
    rf_forecast, rf_mape, rf_model = train_random_forest(df)
    results['Random Forest'] = {'forecast': rf_forecast, 'mape': rf_mape, 'model': rf_model}
    print(f"Random Forest MAPE: {rf_mape:.2f}%")
    
    print("Training Prophet model...")
    prophet_forecast, prophet_mape, prophet_model = train_prophet(df)
    results['Prophet'] = {'forecast': prophet_forecast, 'mape': prophet_mape, 'model': prophet_model}
    print(f"Prophet MAPE: {prophet_mape:.2f}%")
    
    print("Training LSTM model...")
    lstm_forecast, lstm_mape, lstm_model = train_lstm(df)
    results['LSTM'] = {'forecast': lstm_forecast, 'mape': lstm_mape, 'model': lstm_model}
    print(f"LSTM MAPE: {lstm_mape:.2f}%")
    
    best_model = min(results.items(), key=lambda x: x[1]['mape'])
    best_name = best_model[0]
    best_forecast = best_model[1]['forecast']
    best_mape = best_model[1]['mape']
    
    all_mapes = {name: data['mape'] for name, data in results.items()}
    
    print(f"\nBest model: {best_name} with MAPE: {best_mape:.2f}%")
    
    return best_forecast, best_name, best_mape, all_mapes


def find_trading_signals(forecast: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    """Find buy and sell signals based on local minima and maxima."""
    if len(forecast) < 3:
        return {'buy_days': [], 'sell_days': []}
    
    local_min_idx = argrelextrema(forecast, np.less, order=2)[0]
    local_max_idx = argrelextrema(forecast, np.greater, order=2)[0]
    
    if len(local_min_idx) == 0:
        local_min_idx = [np.argmin(forecast)]
    if len(local_max_idx) == 0:
        local_max_idx = [np.argmax(forecast)]
    
    buy_days = []
    for idx in local_min_idx:
        buy_days.append({
            'day': int(idx + 1),
            'date': dates[idx].strftime('%Y-%m-%d'),
            'price': float(forecast[idx])
        })
    
    sell_days = []
    for idx in local_max_idx:
        sell_days.append({
            'day': int(idx + 1),
            'date': dates[idx].strftime('%Y-%m-%d'),
            'price': float(forecast[idx])
        })
    
    return {'buy_days': buy_days, 'sell_days': sell_days}


def calculate_strategy_profit(forecast: np.ndarray, investment: float, signals: dict) -> dict:
    """Calculate potential profit from the trading strategy."""
    if not signals['buy_days'] or not signals['sell_days']:
        price_change = (forecast[-1] - forecast[0]) / forecast[0] * 100
        simple_profit = investment * (forecast[-1] / forecast[0]) - investment
        return {
            'strategy': 'hold',
            'profit': float(simple_profit),
            'profit_percent': float(price_change),
            'trades': []
        }
    
    sorted_buys = sorted(signals['buy_days'], key=lambda x: x['day'])
    sorted_sells = sorted(signals['sell_days'], key=lambda x: x['day'])
    
    trades = []
    cash = investment
    shares = 0
    
    all_signals = []
    for b in sorted_buys:
        all_signals.append(('buy', b))
    for s in sorted_sells:
        all_signals.append(('sell', s))
    all_signals.sort(key=lambda x: x[1]['day'])
    
    for signal_type, signal in all_signals:
        if signal_type == 'buy' and cash > 0:
            shares = cash / signal['price']
            trades.append({
                'action': 'buy',
                'day': signal['day'],
                'date': signal['date'],
                'price': signal['price'],
                'shares': float(shares),
                'value': float(cash)
            })
            cash = 0
        elif signal_type == 'sell' and shares > 0:
            value = shares * signal['price']
            trades.append({
                'action': 'sell',
                'day': signal['day'],
                'date': signal['date'],
                'price': signal['price'],
                'shares': float(shares),
                'value': float(value)
            })
            cash = value
            shares = 0
    
    if shares > 0:
        final_value = shares * forecast[-1]
    else:
        final_value = cash
    
    profit = final_value - investment
    profit_percent = (profit / investment) * 100
    
    return {
        'strategy': 'active_trading',
        'initial_investment': float(investment),
        'final_value': float(final_value),
        'profit': float(profit),
        'profit_percent': float(profit_percent),
        'trades': trades
    }


def create_forecast_chart(df: pd.DataFrame, forecast: np.ndarray, ticker: str, 
                         model_name: str, signals: dict) -> str:
    """Create and save forecast chart."""
    history = df.tail(HISTORY_DISPLAY_DAYS).copy()
    
    last_date = history['date'].max()
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=FORECAST_DAYS)
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    ax.plot(history['date'], history['close'], 'b-', linewidth=2, label='Historical Price')
    ax.plot(forecast_dates, forecast, 'r--', linewidth=2, label=f'Forecast ({model_name})')
    
    connection_dates = [history['date'].iloc[-1], forecast_dates[0]]
    connection_prices = [history['close'].iloc[-1], forecast[0]]
    ax.plot(connection_dates, connection_prices, 'g:', linewidth=1, alpha=0.7)
    
    for buy in signals['buy_days']:
        idx = buy['day'] - 1
        if idx < len(forecast_dates):
            ax.scatter(forecast_dates[idx], forecast[idx], color='green', s=100, zorder=5, marker='^')
            ax.annotate('BUY', (forecast_dates[idx], forecast[idx]), textcoords="offset points", 
                       xytext=(0, 10), ha='center', fontsize=8, color='green')
    
    for sell in signals['sell_days']:
        idx = sell['day'] - 1
        if idx < len(forecast_dates):
            ax.scatter(forecast_dates[idx], forecast[idx], color='red', s=100, zorder=5, marker='v')
            ax.annotate('SELL', (forecast_dates[idx], forecast[idx]), textcoords="offset points", 
                       xytext=(0, -15), ha='center', fontsize=8, color='red')
    
    ax.axvline(x=last_date, color='gray', linestyle='--', alpha=0.5, label='Forecast Start')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Price (USD)', fontsize=12)
    ax.set_title(f'{ticker} Stock Price Forecast ({model_name})\n30-Day Prediction', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    chart_dir = Path('python_scripts/charts')
    chart_dir.mkdir(exist_ok=True)
    chart_path = chart_dir / f'{ticker}_forecast_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return str(chart_path)


def log_request(user_id: str, ticker: str, amount: float, model: str, mape: float, profit: float):
    """Log the request to CSV file."""
    log_file = Path('logs.csv')
    
    file_exists = log_file.exists()
    
    with open(log_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        if not file_exists:
            writer.writerow(['user_id', 'timestamp', 'ticker', 'amount', 'selected_model', 'mape', 'profit'])
        
        writer.writerow([
            user_id,
            datetime.datetime.now().isoformat(),
            ticker,
            amount,
            model,
            f"{mape:.2f}",
            f"{profit:.2f}"
        ])


def analyze_stock(ticker: str, investment_amount: float, user_id: str) -> dict:
    """Main function to analyze stock and generate forecast."""
    print(f"\n{'='*60}")
    print(f"Analyzing {ticker} with investment ${investment_amount:,.2f}")
    print(f"{'='*60}\n")
    
    print("Loading stock data from Yahoo Finance...")
    df = load_stock_data(ticker)
    print(f"Loaded {len(df)} days of data")
    print(f"Date range: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
    
    current_price = df['close'].iloc[-1]
    print(f"Current price: ${current_price:.2f}")
    
    print("\nTraining and comparing models...")
    forecast, best_model, best_mape, all_mapes = select_best_model(df)
    
    last_date = df['date'].max()
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=FORECAST_DAYS)
    
    final_price = forecast[-1]
    price_change = final_price - current_price
    price_change_percent = (price_change / current_price) * 100
    
    print("\nFinding trading signals...")
    signals = find_trading_signals(forecast, forecast_dates)
    
    print("\nCalculating strategy profit...")
    profit_info = calculate_strategy_profit(forecast, investment_amount, signals)
    
    print("\nGenerating forecast chart...")
    chart_path = create_forecast_chart(df, forecast, ticker, best_model, signals)
    print(f"Chart saved to: {chart_path}")
    
    print("\nLogging request...")
    log_request(user_id, ticker, investment_amount, best_model, best_mape, profit_info['profit'])
    
    result = {
        'ticker': ticker,
        'investment_amount': investment_amount,
        'current_price': float(current_price),
        'forecast_end_price': float(final_price),
        'price_change': float(price_change),
        'price_change_percent': float(price_change_percent),
        'best_model': best_model,
        'best_mape': float(best_mape),
        'all_model_mapes': all_mapes,
        'forecast_days': FORECAST_DAYS,
        'forecast_dates': [d.strftime('%Y-%m-%d') for d in forecast_dates],
        'forecast_prices': [float(p) for p in forecast],
        'trading_signals': signals,
        'profit_analysis': profit_info,
        'chart_path': chart_path,
        'data_period': f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}",
        'data_points': len(df),
        'analysis_timestamp': datetime.datetime.now().isoformat()
    }
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Best Model: {best_model} (MAPE: {best_mape:.2f}%)")
    print(f"Price Forecast: ${current_price:.2f} -> ${final_price:.2f} ({price_change_percent:+.2f}%)")
    print(f"Potential Profit: ${profit_info['profit']:.2f} ({profit_info['profit_percent']:.2f}%)")
    
    return result


def main():
    if len(sys.argv) < 4:
        print("Usage: python stock_analyzer.py <ticker> <investment_amount> <user_id>")
        print("Example: python stock_analyzer.py AAPL 1000 user123")
        sys.exit(1)
    
    ticker = sys.argv[1].upper()
    
    try:
        investment_amount = float(sys.argv[2])
        if investment_amount <= 0:
            raise ValueError("Investment amount must be positive")
    except ValueError as e:
        print(f"Error: Invalid investment amount - {e}")
        sys.exit(1)
    
    user_id = sys.argv[3]
    
    try:
        result = analyze_stock(ticker, investment_amount, user_id)
        print(json.dumps(result, indent=2))
    except Exception as e:
        error_result = {
            'error': True,
            'message': str(e),
            'ticker': ticker,
            'investment_amount': investment_amount
        }
        print(json.dumps(error_result, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
