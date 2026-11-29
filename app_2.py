import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Multi-City Environmental Dashboard",
    page_icon="🌍",
    layout="wide"
)

# Dashboard title
st.title("🌍 Multi-City Environmental Dashboard")

st.subheader("Air Quality Monitoring and Prediction")

st.write(
    "Monitor air pollution levels and predict "
    "Air Quality Index (AQI) using Machine Learning."
)

# Load dataset
data = pd.read_csv("dataset/cleaned_city_day.csv")

# Show dataset
st.header("Dataset Overview")

st.write("Total Records:", len(data))
st.write("Total Cities:", data["City"].nunique())


# City selection
st.header("Select City")

city = st.selectbox(
    "Choose a city",
    data["City"].dropna().unique()
)

st.write("Selected City:", city) 
# Prepare historical data for forecasting
 
# Display selected city data
city_data = data[data["City"] == city].copy()
# ==================================
# POLLUTANT VISUALIZATIONS
# ==================================

st.header("📊 Air Pollution Visualizations")

# Prepare date column
city_data["Date"] = pd.to_datetime(
    city_data["Date"], errors="coerce"
)

city_data = city_data.sort_values("Date")

# Convert pollutant columns to numeric
for col in ["PM2.5", "PM10", "NO2"]:
    city_data[col] = pd.to_numeric(
        city_data[col], errors="coerce"
    )

# PM2.5 Graph
st.subheader("PM2.5 Trend")

pm25_data = city_data.dropna(
    subset=["Date", "PM2.5"]
)

st.line_chart(
    pm25_data.set_index("Date")["PM2.5"]
)

# PM10 Graph
st.subheader("PM10 Trend")

pm10_data = city_data.dropna(
    subset=["Date", "PM10"]
)

st.line_chart(
    pm10_data.set_index("Date")["PM10"]
)

# NO2 Graph
st.subheader("NO2 Trend")

no2_data = city_data.dropna(
    subset=["Date", "NO2"]
)

st.line_chart(
    no2_data.set_index("Date")["NO2"]
)

st.header(f"Environmental Data - {city}")
st.subheader("Selected City Dataset")
st.dataframe(city_data)

st.write("Total Records:", len(city_data))

# Historical graphs come below this section 
st.header("📊 City-wise AQI Comparison")

# Convert AQI values to numbers
data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")

# Calculate average AQI for each city
city_aqi = data.groupby("City")["AQI"].mean().dropna()

# Display comparison chart
st.bar_chart(city_aqi)

# =====================================
# FUTURE AQI PREDICTION
# =====================================

st.header("🔮 Future AQI Prediction")

st.write("Select a city and future date to forecast AQI.")

# Select future date
selected_date = st.date_input(
    "Select Future Date",
    min_value=pd.Timestamp.now().date() + pd.Timedelta(days=1)
)

st.write("Selected City:", city)
st.write("Selected Date:", selected_date)

# =================================
# FUTURE AQI VALUE AND CATEGORY
# Uses the trained Random Forest and Linear Regression models.
# For the selected future date, the city's typical (median) pollutant
# levels for that calendar month are given to the models, so the
# forecast follows the city's seasonal pattern.
# =================================

st.header("🔮 AQI Prediction Results")

FEATURES = ["PM2.5", "PM10", "NO2", "NO", "SO2", "CO", "O3"]


@st.cache_resource
def load_models():
    rf = joblib.load("saved_models/random_forest_model.pkl")
    lr = joblib.load("saved_models/linear_regression_model.pkl")
    return rf, lr


rf_model, lr_model = load_models()

# Typical pollutant levels of this city in the selected month
future_month = pd.Timestamp(selected_date).month
month_data = city_data[city_data["Date"].dt.month == future_month].copy()

for col in FEATURES:
    month_data[col] = pd.to_numeric(month_data[col], errors="coerce")

if month_data[FEATURES].dropna(how="all").empty:
    st.warning("Not enough historical data for this city and month.")
else:
    X_future = pd.DataFrame([month_data[FEATURES].median()])[FEATURES]

    predicted_category = rf_model.predict(X_future)[0]
    predicted_aqi = max(0, float(lr_model.predict(X_future)[0]))

    col1, col2 = st.columns(2)
    col1.metric("Predicted AQI (Linear Regression)", round(predicted_aqi, 1))
    col2.metric("Predicted AQI Category (Random Forest)", str(predicted_category))

    st.success("AQI prediction completed!")
    st.caption(
        f"Based on {city}'s typical pollutant levels in "
        f"{pd.Timestamp(selected_date).strftime('%B')} (2015–2020 data)."
    )

# =====================================
# PREDICT AQI FROM POLLUTANT LEVELS (manual input)
# =====================================

st.header("🤖 Predict AQI from Pollutant Levels")
st.write(f"Default values are the median levels for {city}. Change them to test.")

cols = st.columns(4)
inputs = {}
for i, f in enumerate(FEATURES):
    default = pd.to_numeric(city_data[f], errors="coerce").median()
    default = 0.0 if pd.isna(default) else float(default)
    inputs[f] = cols[i % 4].number_input(f, min_value=0.0, value=round(default, 2))

if st.button("Predict"):
    X_input = pd.DataFrame([inputs])[FEATURES]
    category = rf_model.predict(X_input)[0]
    aqi_value = max(0, float(lr_model.predict(X_input)[0]))

    c1, c2 = st.columns(2)
    c1.metric("AQI Category (Random Forest)", category)
    c2.metric("AQI Value (Linear Regression)", round(aqi_value, 1))
