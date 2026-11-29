import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("dataset/cleaned_city_day.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Select input features
features = ["PM2.5", "PM10", "NO2", "NO", "SO2", "CO", "O3"]
X = df[features]

# 3. Select target column
y = df["AQI_Bucket"]

# 4. Remove rows with missing target values
valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# 5. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Create Random Forest model
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )
)

# 7. Train model
model.fit(X_train, y_train)

joblib.dump(model, "saved_models/random_forest_model.pkl",compress=3)

print("Random Forest model trained successfully!")

# 8. Make predictions
y_pred = model.predict(X_test)

print("Predictions completed!")

# 9. Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
