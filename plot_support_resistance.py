import os
import pandas as pd
import matplotlib.pyplot as plt

levels_df = pd.read_csv(
    "data/processed/support_resistance.csv"
)

os.makedirs("reports", exist_ok=True)

print("Support & Resistance chart preparation started!")
print("Companies available:", len(levels_df))

for _, stock in levels_df.iterrows():

    ticker = stock["Ticker"]
    company = stock["Company"]

    price_file = (
        f"data/raw/{ticker.replace('.', '_')}_prices.csv"
    )

    if not os.path.exists(price_file):
        print("Price file missing:", price_file)
        continue

    price_df = pd.read_csv(price_file)
    price_df["Date"] = pd.to_datetime(price_df["Date"])
    price_df = price_df.sort_values("Date")

    print("Preparing chart for:", company)

    plt.figure(figsize=(12, 6))

    plt.plot(
        price_df["Date"],
        price_df["Close"],
        label="Closing Price",
        linewidth=1.5
    )

    if pd.notna(stock["Support"]):
        plt.axhline(
            y=stock["Support"],
            linestyle="--",
            label=f'Support: {stock["Support"]:.2f}'
        )

    if pd.notna(stock["Resistance"]):
        plt.axhline(
            y=stock["Resistance"],
            linestyle="--",
            label=f'Resistance: {stock["Resistance"]:.2f}'
        )

    plt.title(f"{company} ({ticker}) - Support & Resistance")
    plt.xlabel("Date")
    plt.ylabel("Stock Price (HKD)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = (
        f"reports/{ticker.replace('.', '_')}_support_resistance.png"
    )

    plt.savefig(output_file, dpi=150)
    plt.close()

    print("Chart saved:", output_file)

print("\nALL SUPPORT & RESISTANCE CHARTS GENERATED!")