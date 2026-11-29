import pandas as pd
import os

# Load the original dataset
file_path = "dataset/city_day.csv"

df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Create date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Save cleaned dataset
os.makedirs("dataset", exist_ok=True)

df.to_csv("dataset/cleaned_city_day.csv", index=False)

print("\nPreprocessing Completed!")
print("Cleaned Dataset Shape:", df.shape)      