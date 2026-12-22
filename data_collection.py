import yfinance as yf
import pandas as pd


def download_stock_data(ticker):
    # Download historical stock market data
    data = yf.download(
        ticker,
        start="2015-01-01",
        end="2026-11-28",
        auto_adjust=True,
        multi_level_index=False
    )

    # Make sure data was downloaded successfully
    if data.empty:
        raise ValueError(f"No data found for {ticker}")

    # Select the required features
    data = data[["Open", "High", "Low", "Close", "Volume"]]

    # Remove missing values
    data = data.dropna()

    return data


if __name__ == "__main__":
    data = download_stock_data("AAPL")

    print("First 5 rows:")
    print(data.head())

    print("\nLast 5 rows:")
    print(data.tail())

    print("\nDataset size:")
    print(data.shape)
