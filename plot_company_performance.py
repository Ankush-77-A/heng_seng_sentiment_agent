import pandas as pd
import matplotlib.pyplot as plt
import os

# Load company performance results
df = pd.read_csv("data/processed/company_performance.csv")

# Sort by ticker
df = df.sort_values("Ticker")

# Create comparison chart
plt.figure(figsize=(12, 6))

x = range(len(df))
width = 0.35

plt.bar(
    [i - width/2 for i in x],
    df["Model_MAE"],
    width,
    label="AI Model MAE"
)

plt.bar(
    [i + width/2 for i in x],
    df["Baseline_MAE"],
    width,
    label="Baseline MAE"
)

plt.xticks(x, df["Ticker"])
plt.ylabel("Mean Absolute Error (MAE)")
plt.title("AI Model vs Baseline - Per Company Walk-Forward Validation")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
os.makedirs("reports", exist_ok=True)
plt.savefig("reports/company_performance_comparison.png", dpi=300)

plt.show()

print("Chart saved: reports/company_performance_comparison.png")