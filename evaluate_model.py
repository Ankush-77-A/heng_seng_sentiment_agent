
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("data/processed/model_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Ticker", "Date"]).copy()

# Historical return features
for lag in [1, 2, 3, 5]:
    df[f"return_lag_{lag}"] = (
        df.groupby("Ticker")["Close"].pct_change(lag)
    )

df["return_1d"] = df.groupby("Ticker")["Close"].pct_change()

# Moving averages and volatility
for window in [5, 10, 20]:
    df[f"ma_ratio_{window}"] = (
        df.groupby("Ticker")["Close"]
        .transform(lambda x: x / x.rolling(window).mean())
    )

    df[f"volatility_{window}"] = (
        df.groupby("Ticker")["return_1d"]
        .transform(lambda x: x.rolling(window).std())
    )

# Target: next-day return
df["next_return"] = df["next_close"] / df["Close"] - 1
df["target_date"] = df.groupby("Ticker")["Date"].shift(-1)

# Shift sentiment to avoid same-day information leakage
sentiment_columns = [
    "news_count",
    "avg_sentiment",
    "positive_news",
    "negative_news"
]

for column in sentiment_columns:
    df[column] = df.groupby("Ticker")[column].shift(1)

# Clean data
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna().copy()

# Features
feature_columns = [
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_5",
    "ma_ratio_5",
    "ma_ratio_10",
    "ma_ratio_20",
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

# Walk-forward validation
all_dates = sorted(df["Date"].unique())

initial_train_size = int(len(all_dates) * 0.60)
remaining_dates = all_dates[initial_train_size:]

test_blocks = np.array_split(remaining_dates, 5)

results = []

for fold, test_dates in enumerate(test_blocks, start=1):

    if len(test_dates) == 0:
        continue

    test_start = test_dates[0]

    train_mask = (
        (df["Date"] < test_start) &
        (df["target_date"] < test_start)
    )

    

    test_mask = df["Date"].isin(test_dates)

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

    predicted_returns = model.predict(X_test)

    # Convert returns into predicted prices
    predicted_prices = (
        df.loc[test_mask, "Close"].values
        * (1 + predicted_returns)
    )

    actual_prices = df.loc[test_mask, "next_close"].values
    baseline_prices = df.loc[test_mask, "Close"].values

    # Metrics
    model_mae = mean_absolute_error(
        actual_prices, predicted_prices
    )

    baseline_mae = mean_absolute_error(
        actual_prices, baseline_prices
    )

    model_rmse = np.sqrt(
        mean_squared_error(actual_prices, predicted_prices)
    )

    direction_accuracy = np.mean(
        (y_test.values > 0) == (predicted_returns > 0)
    )

    results.append({
        "Fold": fold,
        "Test_Start": pd.to_datetime(test_dates[0]).date(),
        "Test_End": pd.to_datetime(test_dates[-1]).date(),
        "Train_Rows": len(X_train),
        "Test_Rows": len(X_test),
        "Model_MAE": round(model_mae, 4),
        "Baseline_MAE": round(baseline_mae, 4),
        "RMSE": round(model_rmse, 4),
        "Direction_Accuracy_%": round(direction_accuracy * 100, 2)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nWALK-FORWARD VALIDATION RESULTS")
print("=" * 70)
print(results_df.to_string(index=False))

print("\nAVERAGE PERFORMANCE")
print("=" * 40)
print("Average Model MAE:", round(results_df["Model_MAE"].mean(), 4))
print("Average Baseline MAE:", round(results_df["Baseline_MAE"].mean(), 4))
print("Average RMSE:", round(results_df["RMSE"].mean(), 4))
print("Average Direction Accuracy:",
      round(results_df["Direction_Accuracy_%"].mean(), 2), "%")

# Compare model with baseline
if results_df["Model_MAE"].mean() < results_df["Baseline_MAE"].mean():
    print("\nModel beats baseline on average.")
else:
    print("\nModel does NOT beat baseline on average.")

# Save results
results_df.to_csv(
    "data/processed/walk_forward_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: data/processed/walk_forward_results.csv")
