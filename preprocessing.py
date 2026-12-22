import pandas as pd
from data_collection import download_stock_data


def calculate_indicators(data):

    # Create a copy of the original dataset
    data = data.copy()

    # 1. Calculate 20-day Moving Average
    data["MA"] = data["Close"].rolling(window=20).mean()

    # 2. Calculate 14-day RSI
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain / avg_loss

    data["RSI"] = 100 - (100 / (1 + rs))

    # Handle periods with no gains or losses
    data.loc[(avg_loss == 0) & (avg_gain == 0), "RSI"] = 50

    # 3. Calculate MACD
    ema_12 = data["Close"].ewm(
        span=12, adjust=False
    ).mean()

    ema_26 = data["Close"].ewm(
        span=26, adjust=False
    ).mean()

    data["MACD"] = ema_12 - ema_26

    # Remove rows with missing indicator values
    data = data.dropna()

    return data

def calculate_relative_features(data):

    data = data.copy()

    # Previous trading day's closing price
    previous_close = data["Close"].shift(1)

    # 1. Daily percentage return
    data["Daily_Return"] = data["Close"].pct_change()

    # 2. Overnight price change
    data["Overnight_Return"] = (
        data["Open"] - previous_close
    ) / previous_close

    # 3. Relative daily price range
    data["Price_Range"] = (
        data["High"] - data["Low"]
    ) / data["Open"]

    # 4. Intraday price movement
    data["Intraday_Return"] = (
        data["Close"] - data["Open"]
    ) / data["Open"]

    # 5. Percentage change in trading volume
    data["Volume_Change"] = data["Volume"].pct_change()

    # 6. Relative distance from Moving Average
    data["MA_Relative"] = (
        data["Close"] - data["MA"]
    ) / data["MA"]

    # 7. Normalize MACD relative to stock price
    data["MACD_Relative"] = (
        data["MACD"] / data["Close"]
    )

    # Remove missing and infinite values
    data = data.replace(
        [float("inf"), float("-inf")], float("nan")
    ).dropna()

    return data

def create_target(data):

    data = data.copy()

    # Get the next trading day's closing price
    data["Next_Close"] = data["Close"].shift(-1)

    # Remove the last row because its future price is unknown
    data = data.dropna(subset=["Next_Close"])

    # 1 = price increases, 0 = decreases or stays the same
    data["Target"] = (
        data["Next_Close"] > data["Close"]
    ).astype(int)

    # Remove future price to prevent data leakage
    data = data.drop(columns=["Next_Close"])

    return data


def prepare_datasets(data):

    # Features for the baseline model
    baseline_features = [
        "Daily_Return",
        "Overnight_Return",
        "Price_Range",
        "Intraday_Return",
        "Volume_Change"
    ]

    # Features for the proposed model
    proposed_features = [
        "Daily_Return",
        "Overnight_Return",
        "Price_Range",
        "Intraday_Return",
        "Volume_Change",
        "MA_Relative",
        "RSI",
        "MACD_Relative"
    ]

    X_baseline = data[baseline_features]
    X_proposed = data[proposed_features]

    y = data["Target"]

    # Use 80% for training and 20% for testing
    split = int(len(data) * 0.8)

    X_baseline_train = X_baseline.iloc[:split]
    X_baseline_test = X_baseline.iloc[split:]

    X_proposed_train = X_proposed.iloc[:split]
    X_proposed_test = X_proposed.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    return (
        X_baseline_train,
        X_baseline_test,
        X_proposed_train,
        X_proposed_test,
        y_train,
        y_test
    )


if __name__ == "__main__":

    data = download_stock_data("AAPL")

    data = calculate_indicators(data)

    data = calculate_relative_features(data)

    data = create_target(data)

    print("Dataset with target variable:")
    print(data.head())

    (
        X_baseline_train,
        X_baseline_test,
        X_proposed_train,
        X_proposed_test,
        y_train,
        y_test
    ) = prepare_datasets(data)

    print("\nBaseline training:", X_baseline_train.shape)
    print("Baseline testing:", X_baseline_test.shape)

    print("\nProposed training:", X_proposed_train.shape)
    print("Proposed testing:", X_proposed_test.shape)

    print("\nTarget distribution:")
    print(data["Target"].value_counts())
