import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the dataset
df = pd.read_csv("dataset/cleaned_city_day.csv") 

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Select input features
features = ["PM2.5", "PM10", "NO2", "NO", "SO2", "CO", "O3"]

X = df[features]

# 3. Select target column
y = df["AQI"] 

print("AQI column selected successfully!")
print("Available AQI values:", y.notna().sum())

# 4. Remove rows where AQI is missing
valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# 5. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Create the Linear Regression model
model = make_pipeline(
    SimpleImputer(strategy="median"),
    LinearRegression()
)

# 7. Train the model
model.fit(X_train, y_train)

print("Linear Regression model trained successfully!")

# 8. Predict AQI
y_pred = model.predict(X_test)

print("AQI predictions completed!")
print(" First 5 predictions:", y_pred[:5])

# 9. Evaluate the model
print("Linear Regression Results")
print("-------------------------")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2 Score:", r2_score(y_test, y_pred)) 
print("Python file is running!") 

joblib.dump(model,"saved_models/linear_regression_model.pkl")
print("Linear regression model saved successfully !")
 