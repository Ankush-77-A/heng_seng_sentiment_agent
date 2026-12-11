import streamlit as st
import pandas as pd
import os
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heng Seng Stock Intelligence",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Hong Kong Stock Sentiment & Price Prediction")
st.caption("AI-powered stock analysis and technical indicators")

# --------------------------------------------------
# COMPANY SELECTION
# --------------------------------------------------

companies = {
    "Tencent": "0700.HK",
    "Alibaba": "9988.HK",
    "Meituan": "3690.HK",
    "Xiaomi": "1810.HK",
    "HSBC": "0005.HK"
}

st.sidebar.title("Stock Selection")

selected_company = st.sidebar.selectbox(
    "Choose a company",
    list(companies.keys())
)

ticker = companies[selected_company]
file_ticker = ticker.replace(".", "_")

# DATA FILE PATHS

prediction_file = "data/processed/model_predictions.csv"

return_file = "data/processed/return_model_predictions.csv"

sentiment_file = "data/processed/news_sentiment.csv"

st.sidebar.write(f"Ticker: {ticker}")

# --------------------------------------------------
# LOAD PRICE DATA
# --------------------------------------------------

price_file = f"data/raw/{file_ticker}_prices.csv"

if os.path.exists(price_file):

    prices = pd.read_csv(price_file)

    if "Date" in prices.columns:
        prices["Date"] = pd.to_datetime(prices["Date"])
        prices = prices.sort_values("Date")

    st.subheader(f"{selected_company} ({ticker})")

    latest_price = prices["Close"].iloc[-1]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Latest Closing Price",
        f"HKD {latest_price:.2f}"
    )

    col2.metric(
        "Total Trading Records",
        len(prices)
    )

    col3.metric(
        "Latest Trading Date",
        str(prices["Date"].iloc[-1].date())
        if "Date" in prices.columns else "Unavailable"
    )

    # PRICE CHART

    st.subheader("Historical Stock Price")

    if "Date" in prices.columns:
        chart = go.Figure()

        chart.add_trace(
            go.Scatter(
                x=prices["Date"],
                y=prices["Close"],
                mode="lines",
                name="Closing Price"
            )
        )

        chart.update_layout(
            xaxis_title="Date",
            yaxis_title="Price (HKD)",
            hovermode="x unified"
        )

        st.plotly_chart(chart, use_container_width=True)

    # RECENT DATA

    st.subheader("Recent Stock Data")
    st.dataframe(prices.tail(10), use_container_width=True)

else:
    st.error(f"Price data not found: {price_file}")

# --------------------------------------------------
# SUPPORT & RESISTANCE
# --------------------------------------------------

st.divider()
st.header("Technical Analysis")

sr_file = "data/processed/support_resistance.csv"

if os.path.exists(sr_file):

    sr_data = pd.read_csv(sr_file)

    company_data = sr_data[sr_data["Ticker"] == ticker]

    if not company_data.empty:

        row = company_data.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Support",
            f"{row['Support']:.2f}"
            if pd.notna(row["Support"]) else "Not Found"
        )

        col2.metric(
            "Resistance",
            f"{row['Resistance']:.2f}"
            if pd.notna(row["Resistance"]) else "Not Found"
        )

        col3.metric(
            "Technical Signal",
            str(row["Technical_Signal"])
        )

        st.write("**Market Zone:**", row["Market_Zone"])

    else:
        st.warning("No technical analysis found for this company.")

else:
    st.warning("Support and resistance data not found.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

# --------------------------------------------------
# COMPANY-WISE PERFORMANCE COMPARISON
# --------------------------------------------------

st.divider()
st.header("🏢 Company-wise Performance Comparison")

if os.path.exists(prediction_file):

    all_predictions = pd.read_csv(prediction_file)

    comparison = all_predictions.groupby(
        ["Ticker", "Company"]
    ).apply(
        lambda group: pd.Series({
            "MAE": (
                group["next_close"] -
                group["predicted_close"]
            ).abs().mean(),

            "RMSE": (
                (
                    group["next_close"] -
                    group["predicted_close"]
                ) ** 2
            ).mean() ** 0.5,

            "Directional Accuracy (%)": (
                group.apply(
                    lambda row:
                    (
                        "UP" if row["next_close"] > row["Close"]
                        else "DOWN" if row["next_close"] < row["Close"]
                        else "FLAT"
                    ) == row["predicted_direction"],
                    axis=1
                ).mean() * 100
            ),

            "Test Records": len(group)
        }),
        include_groups=False
    ).reset_index()

    st.subheader("Model Performance by Company")

    st.dataframe(
        comparison.round(3),
        use_container_width=True
    )

    # MAE COMPARISON CHART

    st.subheader("Prediction Error Comparison")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=comparison["Company"],
            y=comparison["MAE"],
            name="MAE"
        )
    )

    fig.update_layout(
        xaxis_title="Company",
        yaxis_title="Mean Absolute Error (HKD)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.warning("Prediction data unavailable.")

# --------------------------------------------------
# OVERALL NEWS SENTIMENT COMPARISON
# --------------------------------------------------

st.divider()
st.header("🌏 Overall Market Sentiment Comparison")

if os.path.exists(sentiment_file):

    all_sentiment = pd.read_csv(sentiment_file)

    sentiment_comparison = all_sentiment.groupby(
        "company"
    ).agg(
        Average_Sentiment=("sentiment_score", "mean"),
        Total_News=("sentiment_score", "count")
    ).reset_index()

    st.dataframe(
        sentiment_comparison.round(3),
        use_container_width=True
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=sentiment_comparison["company"],
            y=sentiment_comparison["Average_Sentiment"],
            name="Average Sentiment"
        )
    )

    fig.update_layout(
        title="Average News Sentiment by Company",
        xaxis_title="Company",
        yaxis_title="Average Sentiment Score"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# --------------------------------------------------
# MACHINE LEARNING PRICE PREDICTIONS
# --------------------------------------------------

st.divider()
st.header("🤖 Machine Learning Price Predictions")

prediction_file = "data/processed/model_predictions.csv"
return_file = "data/processed/return_model_predictions.csv"

if os.path.exists(prediction_file):

    predictions = pd.read_csv(prediction_file)

    company_predictions = predictions[
        predictions["Ticker"] == ticker
    ].copy()

    if not company_predictions.empty:

        company_predictions["Date"] = pd.to_datetime(
            company_predictions["Date"]
        )

        company_predictions = company_predictions.sort_values(
            "Date"
        )

        latest = company_predictions.iloc[-1]

        st.subheader("Random Forest Price Model")

        st.caption(
            "Latest available out-of-sample test prediction. "
            "This is historical model evaluation, not a live forecast."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Input Closing Price",
            f"HKD {latest['Close']:.2f}"
        )

        col2.metric(
            "Predicted Next Close",
            f"HKD {latest['predicted_close']:.2f}"
        )

        col3.metric(
            "Actual Next Close",
            f"HKD {latest['next_close']:.2f}"
        )

        st.write(
            "**Model Direction:**",
            latest["predicted_direction"]
        )

        # MODEL PERFORMANCE

        st.subheader("Model Performance")

        errors = (
            company_predictions["next_close"]
            - company_predictions["predicted_close"]
        )

        mae = errors.abs().mean()
        rmse = (errors.pow(2).mean()) ** 0.5

        actual_direction = company_predictions.apply(
            lambda row: "UP"
            if row["next_close"] > row["Close"]
            else "DOWN"
            if row["next_close"] < row["Close"]
            else "FLAT",
            axis=1
        )

        direction_accuracy = (
            actual_direction ==
            company_predictions["predicted_direction"]
        ).mean() * 100

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{mae:.3f}")
        col2.metric("RMSE", f"{rmse:.3f}")
        col3.metric(
            "Directional Accuracy",
            f"{direction_accuracy:.2f}%"
        )

        # ACTUAL VS PREDICTED CHART

        st.subheader("Actual vs Predicted Closing Prices")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=company_predictions["Date"],
                y=company_predictions["next_close"],
                mode="lines",
                name="Actual Next Close"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=company_predictions["Date"],
                y=company_predictions["predicted_close"],
                mode="lines",
                name="Predicted Next Close"
            )
        )

        fig.update_layout(
            xaxis_title="Prediction Date",
            yaxis_title="Stock Price (HKD)",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # PREDICTION HISTORY

        st.subheader("Prediction History")

        st.dataframe(
            company_predictions.tail(10).sort_values(
                "Date",
                ascending=False
            ),
            use_container_width=True
        )

    else:
        st.warning("No predictions found for this company.")

else:
    st.warning("Price prediction file not found.")

# --------------------------------------------------
# RETURN MODEL
# --------------------------------------------------

st.divider()
st.subheader("📊 Return Prediction Model")

if os.path.exists(return_file):

    return_predictions = pd.read_csv(return_file)

    return_company = return_predictions[
        return_predictions["Ticker"] == ticker
    ].copy()

    if not return_company.empty:

        return_company["Date"] = pd.to_datetime(
            return_company["Date"]
        )

        return_company = return_company.sort_values("Date")

        latest_return = return_company.iloc[-1]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Return",
            f"{latest_return['predicted_return'] * 100:.3f}%"
        )

        col2.metric(
            "Predicted Closing Price",
            f"HKD {latest_return['predicted_close']:.2f}"
        )

        col3.metric(
            "Predicted Direction",
            latest_return["predicted_direction"]
        )

        st.caption(
            "Historical out-of-sample return model result, "
            "not a live trading signal."
        )

    else:
        st.warning("No return predictions found for this company.")

else:
    st.warning("Return prediction file not found.")

st.divider()

# --------------------------------------------------
# NEWS SENTIMENT ANALYSIS
# --------------------------------------------------

st.divider()
st.header("📰 News Sentiment Analysis")

sentiment_file = "data/processed/news_sentiment.csv"

if os.path.exists(sentiment_file):

    sentiment_data = pd.read_csv(sentiment_file)

    company_sentiment = sentiment_data[
        sentiment_data["ticker"] == ticker
    ].copy()

    if not company_sentiment.empty:

        avg_sentiment = company_sentiment[
            "sentiment_score"
        ].mean()

        positive_count = (
            company_sentiment["sentiment"] == "Positive"
        ).sum()

        negative_count = (
            company_sentiment["sentiment"] == "Negative"
        ).sum()

        neutral_count = (
            company_sentiment["sentiment"] == "Neutral"
        ).sum()

        total_news = len(company_sentiment)

        # SENTIMENT METRICS

        st.subheader("Sentiment Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Average Sentiment",
            f"{avg_sentiment:.3f}"
        )

        col2.metric(
            "Positive News",
            positive_count
        )

        col3.metric(
            "Negative News",
            negative_count
        )

        col4.metric(
            "Total Articles",
            total_news
        )

        # SENTIMENT INTERPRETATION

        if avg_sentiment > 0.05:
            st.success("Overall News Sentiment: Positive")

        elif avg_sentiment < -0.05:
            st.error("Overall News Sentiment: Negative")

        else:
            st.info("Overall News Sentiment: Neutral")

        # SENTIMENT DISTRIBUTION

        st.subheader("News Sentiment Distribution")

        sentiment_counts = company_sentiment[
            "sentiment"
        ].value_counts()

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=sentiment_counts.index,
                    values=sentiment_counts.values,
                    hole=0.4
                )
            ]
        )

        fig.update_layout(
            title="Positive vs Negative vs Neutral News"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # RECENT NEWS

        st.subheader("Recent News Headlines")

        if "published" in company_sentiment.columns:
            company_sentiment["published"] = pd.to_datetime(
                company_sentiment["published"],
                errors="coerce"
            )

            company_sentiment = company_sentiment.sort_values(
                "published",
                ascending=False
            )

        display_columns = [
            "published",
            "title",
            "sentiment",
            "sentiment_score",
            "source"
        ]

        display_columns = [
            col for col in display_columns
            if col in company_sentiment.columns
        ]

        st.dataframe(
            company_sentiment[display_columns].head(10),
            use_container_width=True
        )

    else:
        st.warning(
            "No news sentiment data available for this company."
        )

else:
    st.warning("News sentiment dataset not found.")

st.caption(
    "Heng Seng Sentiment Price Prediction Agent | "
    "AI Internship Assessment Project"
)
