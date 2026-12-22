import numpy as np
import pandas as pd

from data_collection import download_stock_data

from preprocessing import (
    calculate_indicators,
    calculate_relative_features,
    create_target,
    prepare_datasets
)

from model import train_model
from evaluation import evaluate_model


def run_experiment(ticker):

    print(f"\n{'=' * 50}")
    print(f"Evaluating {ticker}")
    print("=" * 50)

    # Download and preprocess stock data
    data = download_stock_data(ticker)
    data = calculate_indicators(data)
    data = calculate_relative_features(data)
    data = create_target(data)

    # Prepare datasets
    (
        X_baseline_train,
        X_baseline_test,
        X_proposed_train,
        X_proposed_test,
        y_train,
        y_test
    ) = prepare_datasets(data)

    # Train both models
    baseline_model = train_model(
        X_baseline_train, y_train
    )

    proposed_model = train_model(
        X_proposed_train, y_train
    )

    # Generate predictions
    baseline_predictions = baseline_model.predict(
        X_baseline_test
    )

    proposed_predictions = proposed_model.predict(
        X_proposed_test
    )

    always_up_predictions = np.ones(
        len(y_test), dtype=int
    )

    # Evaluate all three approaches
    baseline_results = evaluate_model(
        y_test, baseline_predictions, "Baseline"
    )

    proposed_results = evaluate_model(
        y_test, proposed_predictions, "Proposed"
    )

    benchmark_results = evaluate_model(
        y_test, always_up_predictions, "Always-UP"
    )

    # Store the results
    return [
        {
            "Stock": ticker,
            "Model": "Baseline",
            **baseline_results
        },
        {
            "Stock": ticker,
            "Model": "Proposed",
            **proposed_results
        },
        {
            "Stock": ticker,
            "Model": "Always-UP",
            **benchmark_results
        }
    ]


if __name__ == "__main__":

    stocks = ["AAPL", "MSFT", "TSLA", "JPM", "WMT"]

    all_results = []

    # Run the experiment for every stock
    for ticker in stocks:
        results = run_experiment(ticker)
        all_results.extend(results)

    # Create a results table
    results_df = pd.DataFrame(all_results)

    print("\nFINAL RESULTS:")
    print(results_df.round(4).to_string(index=False))

    # Calculate average performance across stocks
    average_results = results_df.groupby("Model")[
        ["Accuracy", "Precision", "Recall", "F1-score"]
    ].mean()

    print("\nAVERAGE PERFORMANCE:")
    print(average_results.round(4))

    # Save results for the research paper
    results_df.to_csv(
        "multi_stock_results.csv", index=False
    )

    average_results.to_csv(
        "average_results.csv"
    )
