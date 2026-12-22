import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_collection import download_stock_data

from preprocessing import (
    calculate_indicators,
    calculate_relative_features,
    create_target,
    prepare_datasets
)

from model import train_model


def evaluate_model(y_test, predictions, model_name):

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Display evaluation results
    print(f"\n{model_name} Results")
    print("-" * 35)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # Display confusion matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ))

    # Check prediction distribution
    print("\nPrediction Distribution:")
    print(pd.Series(predictions).value_counts())

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


if __name__ == "__main__":

    # Collect and preprocess data
    data = download_stock_data("AAPL")

    data = calculate_indicators(data)

    data = calculate_relative_features(data)

    data = create_target(data)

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

    # Simple benchmark that always predicts UP
    always_up_predictions = np.ones(
        len(y_test), dtype=int
    )

    # Evaluate all three approaches
    baseline_results = evaluate_model(
        y_test,
        baseline_predictions,
        "Baseline Model"
    )

    proposed_results = evaluate_model(
        y_test,
        proposed_predictions,
        "Proposed Model"
    )

    benchmark_results = evaluate_model(
        y_test,
        always_up_predictions,
        "Always-UP Benchmark"
    )

    # Create a comparison table
    comparison = pd.DataFrame({
        "Baseline": baseline_results,
        "Proposed": proposed_results,
        "Always-UP": benchmark_results
    })

    print("\nFinal Performance Comparison:")
    print(comparison.round(4))

    # Save results for the research paper
    comparison.to_csv("experiment_2_results.csv")
