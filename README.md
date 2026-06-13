# House Price Prediction using Linear Regression

## Objective

The objective of this project is to predict house sale prices using a Linear Regression model. The model uses simple house features like living area, number of bedrooms, and number of full bathrooms.

## Dataset Information

Dataset used: **House Prices - Advanced Regression Techniques** from Kaggle.

Required file:

```text
dataset/train.csv
```

The project uses these columns from the dataset:

- `GrLivArea`: Above ground living area in square feet
- `BedroomAbvGr`: Number of bedrooms above ground
- `FullBath`: Number of full bathrooms
- `SalePrice`: Final sale price of the house

## Libraries Used

- pandas
- numpy
- scikit-learn
- matplotlib

## Methodology

1. Load the dataset using pandas.
2. Select `GrLivArea`, `BedroomAbvGr`, and `FullBath` as input features.
3. Select `SalePrice` as the target variable.
4. Remove rows with missing values.
5. Split the data into training and testing sets.
6. Train a Linear Regression model.
7. Predict house prices using the test data.
8. Evaluate the model using MAE, RMSE, and R2 Score.
9. Save graphs inside the `images` folder.

## Evaluation Metrics

- **MAE**: Mean Absolute Error shows the average absolute difference between actual and predicted prices.
- **RMSE**: Root Mean Squared Error shows the prediction error with more penalty for larger mistakes.
- **R2 Score**: Shows how well the model explains the variation in house prices.

## Results

After running the project, the script prints the model performance in the terminal.

The following graphs are also generated:

- `images/actual_vs_predicted.png`
- `images/feature_coefficients.png`

The exact results may change slightly depending on the train-test split, but the same `random_state` is used to keep the output consistent.

## Future Improvements

- Add more useful features from the dataset.
- Handle categorical columns using encoding.
- Try other models like Random Forest or Gradient Boosting.
- Perform better feature scaling and data cleaning.
- Tune model parameters and compare different algorithms.

## How to Run the Project

1. Download `train.csv` from the Kaggle House Prices dataset.
2. Place the file inside the `dataset` folder.
3. Install the required libraries:

```bash
py -m pip install -r requirements.txt
```

4. If you want to download the dataset using KaggleHub, run:

```bash
py download_dataset.py
```

This will save the file as:

```text
dataset/train.csv
```

If KaggleHub shows `User is not authenticated`, create a Kaggle API token:

1. Go to Kaggle account settings.
2. Click **Create New Token**.
3. Move the downloaded `kaggle.json` file to:

```text
C:\Users\<your-user-name>\.kaggle\kaggle.json
```

Also make sure you have opened the competition page and accepted the competition rules.

5. Run the Python file:

```bash
py house_price_prediction.py
```

## Project Structure

```text
CODECRAFT_ML_01/
|
+-- dataset/
|   +-- train.csv
+-- images/
+-- download_dataset.py
+-- house_price_prediction.py
+-- requirements.txt
+-- README.md
```
