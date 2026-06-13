import os
import sys


def main():
    # File and folder paths
    dataset_path = os.path.join("dataset", "train.csv")
    images_folder = "images"

    # Create images folder if it is not available
    os.makedirs(images_folder, exist_ok=True)

    # Check if dataset file exists
    if not os.path.exists(dataset_path):
        print("Dataset file not found.")
        print("Please place the Kaggle train.csv file inside the dataset folder.")
        print("Expected path:", dataset_path)
        sys.exit(1)

    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    # Load the dataset
    try:
        data = pd.read_csv(dataset_path)
    except Exception as error:
        print("Error while reading the dataset:", error)
        sys.exit(1)

    # Select input features and target column
    features = ["GrLivArea", "BedroomAbvGr", "FullBath"]
    target = "SalePrice"
    needed_columns = features + [target]

    # Check if all required columns are present
    missing_columns = [column for column in needed_columns if column not in data.columns]
    if missing_columns:
        print("The dataset is missing these columns:", missing_columns)
        sys.exit(1)

    # Remove rows with missing values in selected columns
    data = data[needed_columns].dropna()

    if data.empty:
        print("No data available after removing missing values.")
        sys.exit(1)

    x = data[features]
    y = data[target]

    # Split data into training and testing parts
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    # Train the Linear Regression model
    model = LinearRegression()
    model.fit(x_train, y_train)

    # Predict prices for test data
    y_pred = model.predict(x_test)

    # Calculate model performance
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\nHouse Price Prediction using Linear Regression")
    print("-" * 50)
    print("Features used:")
    print("1. GrLivArea")
    print("2. BedroomAbvGr")
    print("3. FullBath")
    print("-" * 50)
    print("Model Performance:")
    print(f"Mean Absolute Error (MAE): {mae:,.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:,.2f}")
    print(f"R2 Score: {r2:.4f}")
    print("-" * 50)

    # Plot actual prices vs predicted prices
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, color="royalblue")
    plt.xlabel("Actual SalePrice")
    plt.ylabel("Predicted SalePrice")
    plt.title("Actual vs Predicted House Prices")
    plt.grid(True, linestyle="--", alpha=0.5)

    min_price = min(y_test.min(), y_pred.min())
    max_price = max(y_test.max(), y_pred.max())
    plt.plot([min_price, max_price], [min_price, max_price], color="red", linewidth=2)

    actual_vs_predicted_path = os.path.join(images_folder, "actual_vs_predicted.png")
    plt.tight_layout()
    plt.savefig(actual_vs_predicted_path, dpi=300)
    plt.close()

    # Plot feature coefficients
    coefficients = pd.Series(model.coef_, index=features)

    plt.figure(figsize=(8, 6))
    coefficients.plot(kind="bar", color=["seagreen", "orange", "purple"])
    plt.xlabel("Features")
    plt.ylabel("Coefficient Value")
    plt.title("Feature Coefficients")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    coefficients_path = os.path.join(images_folder, "feature_coefficients.png")
    plt.tight_layout()
    plt.savefig(coefficients_path, dpi=300)
    plt.close()

    print("Graphs saved successfully:")
    print(actual_vs_predicted_path)
    print(coefficients_path)


if __name__ == "__main__":
    main()
