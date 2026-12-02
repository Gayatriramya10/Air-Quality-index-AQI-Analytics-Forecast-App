import streamlit as st
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="Multi-City Environmental Dashboard",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Multi-City Environmental Dashboard")
st.subheader("Air Quality Monitoring and Prediction")
st.write(
    "Monitor air pollution levels and predict "
    "Air Quality Index (AQI) using Linear Regression."
)

# Load dataset
data = pd.read_csv("dataset/cleaned_city_day.csv")

st.header("Dataset Overview")
st.write("Total Records:", len(data))
st.write("Total Cities:", data["City"].nunique())

# City selection
st.header("Select City")
city = st.selectbox("Choose a city", data["City"].dropna().unique())
st.write("Selected City:", city)

city_data = data[data["City"] == city].copy()

# ==================================
# POLLUTANT VISUALIZATIONS
# ==================================
st.header("📊 Air Pollution Visualizations")

city_data["Date"] = pd.to_datetime(city_data["Date"], errors="coerce")
city_data = city_data.sort_values("Date")

for col in ["PM2.5", "PM10", "NO2"]:
    city_data[col] = pd.to_numeric(city_data[col], errors="coerce")

st.subheader("PM2.5 Trend")
pm25_data = city_data.dropna(subset=["Date", "PM2.5"])
st.line_chart(pm25_data.set_index("Date")["PM2.5"])

st.subheader("PM10 Trend")
pm10_data = city_data.dropna(subset=["Date", "PM10"])
st.line_chart(pm10_data.set_index("Date")["PM10"])

st.subheader("NO2 Trend")
no2_data = city_data.dropna(subset=["Date", "NO2"])
st.line_chart(no2_data.set_index("Date")["NO2"])

st.header(f"Environmental Data - {city}")
st.subheader("Selected City Dataset")
st.dataframe(city_data)
st.write("Total Records:", len(city_data))

# City-wise comparison
st.header("📊 City-wise AQI Comparison")
data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")
city_aqi = data.groupby("City")["AQI"].mean().dropna()
st.bar_chart(city_aqi)

# =====================================
# MODEL + HELPERS
# =====================================
FEATURES = ["PM2.5", "PM10", "NO2", "NO", "SO2", "CO", "O3"]


def aqi_category(v):
    # CPCB standard AQI ranges
    if v <= 50:
        return "Good"
    if v <= 100:
        return "Satisfactory"
    if v <= 200:
        return "Moderate"
    if v <= 300:
        return "Poor"
    if v <= 400:
        return "Very Poor"
    return "Severe"


@st.cache_resource
def load_lr_model():
    # General Linear Regression (trained on all cities)
    return joblib.load("saved_models/linear_regression_model.pkl")


@st.cache_resource
def train_city_lr(city_name, _df):
    # Linear Regression trained only on the selected city's data
    d = _df[_df["City"] == city_name][FEATURES + ["AQI"]].apply(
        pd.to_numeric, errors="coerce"
    )
    d = d.dropna(subset=["AQI"])
    d[FEATURES] = d[FEATURES].fillna(d[FEATURES].median())
    d = d.dropna()
    if len(d) < 50:
        return None
    return LinearRegression().fit(d[FEATURES], d["AQI"])


lr_model = load_lr_model()
city_lr_model = train_city_lr(city, data)

# City's own model; fallback to general model if data is too small
active_model = city_lr_model if city_lr_model is not None else lr_model
model_note = (
    f"Linear Regression trained on {city} data."
    if city_lr_model is not None
    else f"Not enough data for {city}, so the general Linear Regression model was used."
)

# =====================================
# FUTURE AQI PREDICTION
# =====================================
st.header("🔮 Future AQI Prediction")
st.write("Select a city and future date to forecast AQI.")

selected_date = st.date_input(
    "Select Future Date",
    min_value=pd.Timestamp.now().date() + pd.Timedelta(days=1)
)

st.write("Selected City:", city)
st.write("Selected Date:", selected_date)

st.header("🔮 AQI Prediction Results")

# Typical pollutant levels of this city in the selected month
future_month = pd.Timestamp(selected_date).month

city_feat = city_data.copy()
for col in FEATURES:
    city_feat[col] = pd.to_numeric(city_feat[col], errors="coerce")

month_data = city_feat[city_feat["Date"].dt.month == future_month]

# Month median -> city median -> all-city median
medians = month_data[FEATURES].median()
medians = medians.fillna(city_feat[FEATURES].median())
medians = medians.fillna(data[FEATURES].apply(pd.to_numeric, errors="coerce").median())

X_future = pd.DataFrame([medians])[FEATURES]

predicted_aqi = max(0, float(active_model.predict(X_future)[0]))
predicted_category = aqi_category(predicted_aqi)

col1, col2 = st.columns(2)
col1.metric("Predicted AQI", round(predicted_aqi, 1))
col2.metric("AQI Category", predicted_category)

st.success("AQI prediction completed!")
if month_data[FEATURES].dropna(how="all").empty:
    st.caption(
        f"{city} has no data for {pd.Timestamp(selected_date).strftime('%B')}, "
        "so the city's overall typical pollutant levels were used. " + model_note
    )
else:
    st.caption(
        f"Based on {city}'s typical pollutant levels in "
        f"{pd.Timestamp(selected_date).strftime('%B')} (2015–2020 data). " + model_note
    )

# =====================================
# PREDICT AQI FROM POLLUTANT LEVELS (manual input)
# =====================================
st.header("🤖 Predict AQI from Pollutant Levels")
st.write(f"Selected City: {city}. Default values are the median levels for {city}. Change them to test.")

cols = st.columns(4)
inputs = {}
for i, f in enumerate(FEATURES):
    default = pd.to_numeric(city_data[f], errors="coerce").median()
    if pd.isna(default):
        default = pd.to_numeric(data[f], errors="coerce").median()
    default = 0.0 if pd.isna(default) else float(default)
    inputs[f] = cols[i % 4].number_input(
        f,
        min_value=0.0,
        value=round(default, 2),
        key=f"{city}_{f}",
    )

if st.button("Predict"):
    X_input = pd.DataFrame([inputs])[FEATURES]
    aqi_value = max(0, float(active_model.predict(X_input)[0]))
    category = aqi_category(aqi_value)

    c1, c2 = st.columns(2)
    c1.metric("AQI Category", category)
    c2.metric("AQI Value", round(aqi_value, 1))
    st.caption(f"City: {city}. " + model_note)
