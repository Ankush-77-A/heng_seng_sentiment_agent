# Hong Kong Stock Sentiment & Price Prediction

An AI-powered stock analysis dashboard combining financial news sentiment, machine learning, and technical indicators to analyze selected Hong Kong-listed companies.

## Project Overview

This project explores whether financial news sentiment and historical market data can help predict the next trading day's stock price direction and price movement.

### Companies Covered

| Ticker | Company |
|---|---|
| 0700.HK | Tencent |
| 9988.HK | Alibaba |
| 3690.HK | Meituan |
| 1810.HK | Xiaomi |
| 0005.HK | HSBC |

## Key Features

- Financial news collection using GDELT.
- News sentiment analysis using VADER.
- Historical stock price collection using Yahoo Finance.
- Data preprocessing and feature engineering.
- Random Forest machine learning models.
- Walk-forward model evaluation.
- Support and resistance detection.
- Technical trading signals.
- Interactive Streamlit dashboard.
- Company performance comparison charts.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- VADER Sentiment
- Yahoo Finance
- GDELT
- Streamlit
- Plotly
- Matplotlib
- Apify integration (scraper setup)

## Project Structure

```text
heng_seng_sentiment_agent/
│
├── app.py
├── fetch_prices.py
├── fetch_news.py
├── analyze_sentiment.py
├── align_news_prices.py
├── prepare_features.py
├── train_model.py
├── train_return_model.py
├── evaluate_model.py
├── analyze_company_performance.py
├── support_resistance.py
├── plot_support_resistance.py
├── plot_company_performance.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── reports/
│
├── requirements.txt
└── .gitignore
```

## Machine Learning Approach

The project uses Random Forest models to investigate next-day stock price prediction.

The workflow includes:

1. Collect historical stock prices.
2. Collect financial news.
3. Calculate news sentiment scores.
4. Align sentiment and price data by trading date.
5. Prepare predictive features.
6. Train machine learning models.
7. Evaluate predictions against a naive baseline.
8. Perform walk-forward validation.

## Model Evaluation

Initial experimental results:

| Metric | Price Model |
|---|---:|
| Test MAE | 3.2796 |
| Test RMSE | 5.6692 |
| Test R² | 0.9985 |
| Directional Accuracy | 49.18% |
| Naive Baseline MAE | 2.7626 |

The initial results show that the model does not consistently outperform the naive baseline. Further improvements in features, sentiment coverage, and validation are required.

## Installation

Clone the repository:

```bash
git clone https://github.com/Ankush-77-A/heng_seng_sentiment_agent.git
cd heng_seng_sentiment_agent
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure API credentials in a local `.env` file if required by the data collection scripts.

Never upload API keys or secrets to GitHub.

## Run the Dashboard

```bash
streamlit run app.py
```

## Future Improvements

- Integrate and validate additional Hong Kong social sentiment sources.
- Improve sentiment classification.
- Add more financial indicators.
- Improve out-of-sample prediction performance.
- Expand historical data coverage.
- Improve model explainability.
- Add automated data updates.

## Disclaimer

This project is developed for educational and research purposes. Its predictions and technical indicators are experimental and should not be treated as financial advice or investment recommendations.

## Author

**Ankush-77-A**

GitHub: https://github.com/Ankush-77-A
