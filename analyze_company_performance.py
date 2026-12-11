
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("data/processed/model_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Ticker", "Date"]).copy()

# Create return features
df["daily_return"] = df.groupby("Ticker")["Close"].pct_change()

for lag in [1, 2, 3, 5]:
    df[f"return_lag_{lag}"] = (
        df.groupby("Ticker")["daily_return"].shift(lag)
    )

# Moving average ratios
for window in [5, 10, 20]:
    ma = df.groupby("Ticker")["Close"].transform(
        lambda x: x.rolling(window).mean()
    )
    df[f"ma_ratio_{window}"] = df["Close"] / ma

# Volatility
for window in [5, 10, 20]:
    df[f"volatility_{window}"] = (
        df.groupby("Ticker")["daily_return"].transform(
            lambda x: x.rolling(window).std()
        )
    )

# Sentiment lag
df["sentiment_lag_1"] = (
    df.groupby("Ticker")["avg_sentiment"].shift(1)
)

# Target and target date
df["next_return"] = df["next_close"] / df["Close"] - 1
df["target_date"] = df.groupby("Ticker")["Date"].shift(-1)

# Ticker encoding
df = pd.get_dummies(df, columns=["Ticker"], prefix="stock")

# Feature columns
feature_cols = [
    "return_lag_1", "return_lag_2", "return_lag_3", "return_lag_5",
    "ma_ratio_5", "ma_ratio_10", "ma_ratio_20",
    "volatility_5", "volatility_10", "volatility_20",
    "sentiment_lag_1"
]

ticker_cols = [c for c in df.columns if c.startswith("stock_")]
feature_cols += ticker_cols

# Clean data
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(
    subset=feature_cols + ["next_return", "target_date"]
).copy()

# Walk-forward split
dates = sorted(df["Date"].unique())
initial_train_size = int(len(dates) * 0.60)
remaining_dates = dates[initial_train_size:]
fold_dates = np.array_split(remaining_dates, 5)

results = []

for fold_num, test_dates in enumerate(fold_dates, 1):

    if len(test_dates) == 0:
        continue

    test_start = test_dates[0]

    # Purge training rows whose target reaches test period
    train = df[
        (df["Date"] < test_start) &
        (df["target_date"] < test_start)
    ].copy()

    test = df[df["Date"].isin(test_dates)].copy()

    if train.empty or test.empty:
        continue

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(train[feature_cols], train["next_return"])
    predictions = model.predict(test[feature_cols])

    test["predicted_return"] = predictions
    test["predicted_close"] = test["Close"] * (1 + predictions)
    test["baseline_close"] = test["Close"]

    test["actual_return"] = test["next_return"]
    test["model_direction"] = np.where(
        test["predicted_return"] > 0, 1, 0
    )
    test["actual_direction"] = np.where(
        test["actual_return"] > 0, 1, 0
    )

    results.append(test)

# Combine out-of-sample predictions
if not results:
    raise ValueError("No validation predictions generated.")

out = pd.concat(results, ignore_index=True)

# Company-wise metrics
summary = []

for ticker_col in ticker_cols:
    ticker_name = ticker_col.replace("stock_", "")
    company_data = out[out[ticker_col] == 1]

    if company_data.empty:
        continue

    model_mae = mean_absolute_error(
        company_data["next_close"],
        company_data["predicted_close"]
    )

    baseline_mae = mean_absolute_error(
        company_data["next_close"],
        company_data["baseline_close"]
    )

    return_mae = mean_absolute_error(
        company_data["actual_return"],
        company_data["predicted_return"]
    )

    direction_accuracy = (
        company_data["model_direction"] ==
        company_data["actual_direction"]
    ).mean() * 100

    summary.append({
        "Ticker": ticker_name,
        "Test_Days": len(company_data),
        "Model_MAE": round(model_mae, 4),
        "Baseline_MAE": round(baseline_mae, 4),
        "Return_MAE": round(return_mae, 6),
        "Direction_Accuracy_%": round(direction_accuracy, 2)
    })

summary_df = pd.DataFrame(summary)

if not summary_df.empty:
    summary_df = summary_df.sort_values("Model_MAE")

print("\n" + "=" * 75)
print("PER-COMPANY WALK-FORWARD PERFORMANCE")
print("=" * 75)
print(summary_df.to_string(index=False))

print("\nMODEL VS BASELINE:")
for _, row in summary_df.iterrows():
    status = (
        "BEATS BASELINE"
        if row["Model_MAE"] < row["Baseline_MAE"]
        else "LOSES TO BASELINE"
    )
    print(f"{row['Ticker']}: {status}")

# Save results
os.makedirs("data/processed", exist_ok=True)

summary_df.to_csv(
    "data/processed/company_performance.csv",
    index=False
)

out.to_csv(
    "data/processed/company_walk_forward_predictions.csv",
    index=False
)

print("\nSaved:")
print("data/processed/company_performance.csv")
print("data/processed/company_walk_forward_predictions.csv")
