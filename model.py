from sklearn.ensemble import RandomForestClassifier

from data_collection import download_stock_data

from preprocessing import (
    calculate_indicators,
    calculate_relative_features,
    create_target,
    prepare_datasets
)


def train_model(X_train, y_train):

    # Initialize the Random Forest classifier
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    # Train the model using historical data
    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":

    # Download historical stock data
    data = download_stock_data("AAPL")

    # Calculate technical indicators
    data = calculate_indicators(data)

    data = calculate_relative_features(data)

    # Create the target variable
    data = create_target(data)

    # Prepare training and testing datasets
    (
        X_baseline_train,
        X_baseline_test,
        X_proposed_train,
        X_proposed_test,
        y_train,
        y_test
    ) = prepare_datasets(data)

    # Train the baseline model
    print("\nTraining baseline model...")

    baseline_model = train_model(
        X_baseline_train,
        y_train
    )

    print("Baseline model trained successfully!")

    # Train the proposed model
    print("\nTraining proposed model...")

    proposed_model = train_model(
        X_proposed_train,
        y_train
    )

    print("Proposed model trained successfully!")

    # Generate predictions
    baseline_predictions = baseline_model.predict(
        X_baseline_test
    )

    proposed_predictions = proposed_model.predict(
        X_proposed_test
    )

    # Display the first 10 predictions
    print("\nBaseline predictions:")
    print(baseline_predictions[:10])

    print("\nProposed predictions:")
    print(proposed_predictions[:10])

    print("\nActual results:")
    print(y_test.iloc[:10].to_numpy())
