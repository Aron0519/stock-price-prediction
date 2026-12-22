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
        "Open", "High", "Low", "Close", "Volume"
    ]

    # Features for the proposed model
    proposed_features = [
        "Open", "High", "Low", "Close", "Volume",
        "MA", "RSI", "MACD"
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
