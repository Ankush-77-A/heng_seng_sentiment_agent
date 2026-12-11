import pandas as pd
import numpy as np
import os

tickers = {
    "0700.HK": "Tencent",
    "9988.HK": "Alibaba",
    "3690.HK": "Meituan",
    "1810.HK": "Xiaomi",
    "0005.HK": "HSBC"
}

def detect_levels(df, window=5, tolerance=0.02, cluster_tolerance=0.01):
    df = df.copy()

    current_price = float(df["Close"].iloc[-1])

    # Identify local swing lows and highs
    df["Swing_Low"] = (
        df["Low"] == df["Low"].rolling(window * 2 + 1, center=True).min()
    )

    df["Swing_High"] = (
        df["High"] == df["High"].rolling(window * 2 + 1, center=True).max()
    )

    lows = df.loc[df["Swing_Low"], "Low"].dropna().tolist()
    highs = df.loc[df["Swing_High"], "High"].dropna().tolist()
    def count_retests(level, price_series, min_gap=3):
        prices = price_series.to_numpy(dtype=float)

        hits = np.where(
            np.abs(prices - level) / level <= cluster_tolerance
        )[0]

        if len(hits) == 0:
            return 0

        touches = 1

        for i in range(1, len(hits)):
            if hits[i] - hits[i - 1] > min_gap:
                touches += 1

        return touches

    # Cluster nearby price levels and count touches
    def cluster_levels(levels):
        levels = sorted(levels)
        clusters = []

        for price in levels:
            if not clusters:
                clusters.append([price])
                continue

            last_cluster = clusters[-1]
            center = np.mean(last_cluster)

            if abs(price - center) / center <= cluster_tolerance:
                last_cluster.append(price)
            else:
                clusters.append([price])

        return [
            {
                "level": float(np.mean(cluster)),
                "touches": len(cluster)
            }
            for cluster in clusters
        ]

    support_clusters = cluster_levels(lows)
    resistance_clusters = cluster_levels(highs)

    # Recalculate touches using actual price retests
    for item in support_clusters:
        item["touches"] = count_retests(
            item["level"],
            df["Low"]
        )

    for item in resistance_clusters:
        item["touches"] = count_retests(
            item["level"],
            df["High"]
        )

    # Select nearby support and resistance levels
    valid_supports = [
        x for x in support_clusters
        if x["level"] < current_price
        and (current_price - x["level"]) / current_price <= tolerance
    ]

    valid_resistances = [
        x for x in resistance_clusters
        if x["level"] > current_price
        and (x["level"] - current_price) / current_price <= tolerance
    ]

    # Strongest nearby levels based on touch count
    support_info = max(
        valid_supports,
        key=lambda x: (x["touches"], x["level"]),
        default=None
    )

    resistance_info = min(
        valid_resistances,
        key=lambda x: (-x["touches"], x["level"]),
        default=None
    )

    support = support_info["level"] if support_info else np.nan
    resistance = resistance_info["level"] if resistance_info else np.nan

    support_touches = support_info["touches"] if support_info else 0
    resistance_touches = resistance_info["touches"] if resistance_info else 0

    support_distance_pct = (
        ((current_price - support) / current_price) * 100
        if not np.isnan(support) else np.nan
    )

    resistance_distance_pct = (
        ((resistance - current_price) / current_price) * 100
        if not np.isnan(resistance) else np.nan
    )

    return (
        support,
        resistance,
        support_touches,
        resistance_touches,
        support_distance_pct,
        resistance_distance_pct
    )

results = []

for ticker, company in tickers.items():
    file_path = f"data/raw/{ticker.replace('.', '_')}_prices.csv"

    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    (
        support,
        resistance,
        support_touches,
        resistance_touches,
        support_distance,
        resistance_distance
    ) = detect_levels(df)

    current_price = df["Close"].iloc[-1]

    if (
        support_touches >= 4
        and resistance_touches >= 4
        and support_distance <= 1.0
        and resistance_distance <= 1.0
    ):
        market_zone = "Between Strong Levels"

    elif support_touches >= 4 and support_distance <= 1.0:
        market_zone = "Near Strong Support"

    elif resistance_touches >= 4 and resistance_distance <= 1.0:
        market_zone = "Near Strong Resistance"

    else:
        market_zone = "No Strong Level Nearby"

    if (
        support_touches >= 4
        and not np.isnan(support_distance)
        and support_distance <= 1.0
        and resistance_touches < 4
    ):
        technical_signal = "BUY"

    elif (
        resistance_touches >= 4
        and not np.isnan(resistance_distance)
        and resistance_distance <= 1.0
        and support_touches < 4
    ):
        technical_signal = "SELL"

    else:
        technical_signal = "HOLD"

    results.append({
        "Ticker": ticker,
        "Company": company,
        "Market_Zone": market_zone,
        "Technical_Signal": technical_signal,
        "Current_Price": round(current_price, 2),
        "Support": round(support, 2) if not np.isnan(support) else None,
        "Support_Touches": support_touches,
        "Support_Distance_%": round(support_distance, 2) if not np.isnan(support_distance) else None,
        "Resistance": round(resistance, 2) if not np.isnan(resistance) else None,
        "Resistance_Touches": resistance_touches,
        "Support_Strength": (
    "Strong" if support_touches >= 4
    else "Moderate" if support_touches >= 2
    else "Weak" if support_touches == 1
    else "Not Found"
),

"Resistance_Strength": (
    "Strong" if resistance_touches >= 4
    else "Moderate" if resistance_touches >= 2
    else "Weak" if resistance_touches == 1
    else "Not Found"
),
        "Resistance_Distance_%": round(resistance_distance, 2) if not np.isnan(resistance_distance) else None
    })

result_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("SUPPORT & RESISTANCE ANALYSIS")
print("=" * 70)
print(result_df.to_string(index=False))

os.makedirs("data/processed", exist_ok=True)

result_df.to_csv(
    "data/processed/support_resistance.csv",
    index=False
)

print("\nSaved: data/processed/support_resistance.csv")