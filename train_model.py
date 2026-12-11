import os
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load prepared dataset
df = pd.read_csv("data/processed/model_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"])

# Sort chronologically
df = df.sort_values("Date").copy()

# Use previous trading day's news sentiment to avoid
# using same-day news that may have appeared after market close
sentiment_columns = [
    "news_count",
    "avg_sentiment",
    "positive_news",
    "negative_news"
]

for column in sentiment_columns:
    df[column] = df.groupby("Ticker")[column].shift(1)

df[sentiment_columns] = df[sentiment_columns].fillna(0)

# Select input features
feature_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "news_count",
    "avg_sentiment",
    "positive_news",
    "negative_news",
    "Ticker"
]

X = df[feature_columns]
y = df["next_close"]

# Convert ticker names into numeric columns
X = pd.get_dummies(X, columns=["Ticker"], dtype=int)

# Chronological 80/20 train-test split
split_date = df["Date"].quantile(0.8)

train_mask = df["Date"] <= split_date
test_mask = df["Date"] > split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

current_close_test = df.loc[test_mask, "Close"]

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

# Naive baseline: tomorrow's close equals today's close
baseline_predictions = current_close_test

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

# Directional accuracy
actual_direction = y_test.values > current_close_test.values
predicted_direction = predictions > current_close_test.values

direction_accuracy = (
    actual_direction == predicted_direction
).mean()

# Display results
print("RANDOM FOREST MODEL RESULTS")
print("-" * 40)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Test begins:", df.loc[test_mask, "Date"].min().date())
print("Test ends:", df.loc[test_mask, "Date"].max().date())

print("\nMODEL PERFORMANCE")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))
print("Directional Accuracy:", round(direction_accuracy * 100, 2), "%")

print("\nNAIVE BASELINE")
print("Baseline MAE:", round(baseline_mae, 4))

# Save predictions
results = df.loc[test_mask, ["Date", "Ticker", "Company", "Close", "next_close"]].copy()

results["predicted_close"] = predictions
results["predicted_direction"] = [
    "UP" if p > c else "DOWN"
    for p, c in zip(predictions, current_close_test)
]

os.makedirs("data/processed", exist_ok=True)

results.to_csv(
    "data/processed/model_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPredictions saved:")
print("data/processed/model_predictions.csv")
