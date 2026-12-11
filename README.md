# Hong Kong Stock Sentiment & Price Analysis

An experimental Python project that combines financial news sentiment, historical stock prices, machine learning, and technical indicators to analyze five Hong Kong-listed companies.

## Project Overview

This project investigates whether financial news sentiment and historical market data can help analyze next-trading-day stock price movements.

**Important:** This is an experimental research project. The current implementation uses one working sentiment source and has not demonstrated reliable predictive performance.

## Companies Covered

| Ticker | Company |
|---|---|
| 0700.HK | Tencent |
| 9988.HK | Alibaba |
| 3690.HK | Meituan |
| 1810.HK | Xiaomi |
| 0005.HK | HSBC |

## Features

- Historical stock price collection using Yahoo Finance.
- Financial news collection using Google News RSS.
- Headline sentiment analysis using VADER.
- Sentiment and stock price data alignment.
- Feature engineering for next-trading-day prediction.
- Random Forest price and return models.
- Walk-forward out-of-sample model evaluation.
- Model comparison against a naive baseline.
- Support and resistance level detection.
- Experimental technical signals.
- Interactive Streamlit dashboard.
- Company performance analysis and charts.

## Sentiment Data Sources and Limitations

The current working news pipeline uses Google News RSS and VADER sentiment analysis.

An Apify-based LIHKG scraper was also explored, but the attempts returned zero usable posts. Therefore, LIHKG sentiment is not currently integrated into the model.

Exa was considered for news collection, but its available API credits were exhausted. No paid credits or services were added.

**Current limitation:** Only one working sentiment source is integrated. The original assessment requirement of at least two sentiment sources is not yet fulfilled.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Yahoo Finance (`yfinance`)
- Google News RSS
- VADER Sentiment
- Streamlit
- Plotly
- Matplotlib
- Apify integration attempt

## Machine Learning Approach

The project follows this workflow:

1. Collect historical stock prices.
2. Collect financial news headlines.
3. Calculate sentiment scores.
4. Align sentiment data with stock prices.
5. Prepare historical and technical features.
6. Create next-trading-day prediction targets.
7. Train Random Forest models.
8. Evaluate predictions using walk-forward validation.
9. Compare model performance against a naive baseline.

The evaluation uses chronological splits and purges training observations whose target dates overlap the test period.

## Walk-Forward Model Evaluation

Latest overall leakage-controlled walk-forward results:

| Metric | Result |
|---|---:|
| Average Model MAE | 3.0365 |
| Average Baseline MAE | 3.0140 |
| Average RMSE | 5.2455 |
| Directional Accuracy | 48.69% |

The model does not outperform the naive baseline on average.

### Company-wise Results

| Ticker | Model MAE | Baseline MAE | Direction Accuracy |
|---|---:|---:|---:|
| 1810.HK | 0.6477 | 0.6368 | 46.81% |
| 3690.HK | 1.6921 | 1.6915 | 53.19% |
| 0005.HK | 1.9796 | 1.9415 | 51.06% |
| 9988.HK | 2.7347 | 2.6784 | 48.40% |
| 0700.HK | 8.2144 | 8.1446 | 50.00% |

The model loses to the baseline for all five companies in this evaluation. These results do not establish a reliable predictive advantage.

## Technical Analysis

The project includes experimental support and resistance detection based on historical price movements.

Technical signals are heuristic indicators, not verified trading strategies. Historical turning-point calculations and the available data may introduce limitations when interpreting past signals.

## Installation

Clone the repository:

```bash
git clone https://github.com/Ankush-77-A/heng_seng_sentiment_agent.git
cd heng_seng_sentiment_agent
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure any required API credentials in a local `.env` file. Never commit API keys, tokens, or other secrets to GitHub.

## Run the Dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

## Important Limitations

- Only one working sentiment source is currently integrated.
- LIHKG scraping attempts returned no usable posts.
- Exa API credits were unavailable.
- Sentiment analysis is based on headlines rather than full article content.
- News coverage is sparse compared with the historical price dataset.
- Calendar-date alignment does not fully account for the exact time a headline was published relative to market closing.
- Walk-forward results show no consistent improvement over the naive baseline.
- Technical signals are experimental and should not be treated as investment recommendations.

## Future Improvements

- Integrate a second reliable sentiment source.
- Improve news coverage and sentiment quality.
- Improve time-aware news and market data alignment.
- Explore additional predictive features.
- Continue testing with strict out-of-sample validation.
- Improve model explainability.

## Disclaimer

This project is for educational and research purposes only. Predictions, sentiment scores, and technical indicators are experimental and should not be considered financial advice or investment recommendations.

## Author

**Ankush-77-A**

GitHub: https://github.com/Ankush-77-A/heng_seng_sentiment_agent
