
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("data/processed/model_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(["Ticker", "Date"]).copy()

# Create historical price features
for lag in [1, 2, 3, 5]:
    df[f"return_lag_{lag}"] = (
        df.groupby("Ticker")["Close"].pct_change(lag)
    )

df["return_1d"] = (
    df.groupby("Ticker")["Close"].pct_change()
)

for window in [5, 10, 20]:
    df[f"ma_{window}"] = (
        df.groupby("Ticker")["Close"]
        .transform(lambda x: x.rolling(window).mean())
    )

    df[f"volatility_{window}"] = (
        df.groupby("Ticker")["return_1d"]
        .transform(lambda x: x.rolling(window).std())
    )

# Predict next-day percentage return
df["next_return"] = (
    df["next_close"] / df["Close"] - 1
)

# Shift sentiment by one trading day
sentiment_columns = [
    "news_count",
    "avg_sentiment",
    "positive_news",
    "negative_news"
]

for column in sentiment_columns:
    df[column] = df.groupby("Ticker")[column].shift(1)

# Remove rows without sufficient historical data
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

# Features
feature_columns = [
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "ma_5",
    "ma_10",
    "ma_20",
    "volatility_5",
    "volatility_10",
    "volatility_20",
    "news_count",
    "avg_sentiment",
    "positive_news",
    "negative_news",
    "Ticker"
]

X = pd.get_dummies(
    df[feature_columns],
    columns=["Ticker"],
    dtype=int
)

y = df["next_return"]

# Chronological split
split_date = df["Date"].quantile(0.8)

train_mask = df["Date"] <= split_date
test_mask = df["Date"] > split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

# Train model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predict returns
predicted_returns = model.predict(X_test)

# Convert predicted returns into prices
predicted_prices = (
    df.loc[test_mask, "Close"].values
    * (1 + predicted_returns)
)

actual_prices = df.loc[test_mask, "next_close"].values
baseline_prices = df.loc[test_mask, "Close"].values

# Evaluate
model_mae = mean_absolute_error(
    actual_prices,
    predicted_prices
)

baseline_mae = mean_absolute_error(
    actual_prices,
    baseline_prices
)

model_rmse = np.sqrt(
    mean_squared_error(actual_prices, predicted_prices)
)

actual_direction = y_test.values > 0
predicted_direction = predicted_returns > 0

direction_accuracy = np.mean(
    actual_direction == predicted_direction
)

print("IMPROVED RETURN MODEL RESULTS")
print("-" * 45)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Model MAE:", round(model_mae, 4))
print("Baseline MAE:", round(baseline_mae, 4))
print("Model RMSE:", round(model_rmse, 4))
print("Directional Accuracy:", round(direction_accuracy * 100, 2), "%")

# Save predictions
results = df.loc[
    test_mask,
    ["Date", "Ticker", "Company", "Close", "next_close"]
].copy()

results["predicted_return"] = predicted_returns
results["predicted_close"] = predicted_prices

results["predicted_direction"] = np.where(
    predicted_returns > 0,
    "UP",
    "DOWN"
)

os.makedirs("data/processed", exist_ok=True)

results.to_csv(
    "data/processed/return_model_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: data/processed/return_model_predictions.csv")
