import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load dataset
data = pd.read_csv("dataset/cleaned_city_day.csv")

# Select features and target
features = ["PM2.5", "PM10", "NO2", "NO", "SO2", "CO", "O3"]

X = data[features]
y = data["AQI"]

# Remove missing target values
valid = y.notna()
X = X[valid]
y = y[valid]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load trained Linear Regression model
model = joblib.load("saved_models/linear_regression_model.pkl")

# Predict
predictions = model.predict(X_test)

# Evaluate
print("MODEL PERFORMANCE")
print("-----------------")
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Score:", r2_score(y_test, predictions))
