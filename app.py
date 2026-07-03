import pandas as pd
import streamlit as st

from pathlib import Path

from preprocess import clean_data, get_features_target
from predict import predict_price
from train_model import MODEL_TYPES, train_and_save_model
from visualization import plot_average_price_by_grade, plot_price_distribution

BASE_DIR = Path(__file__).resolve().parent
MODEL_OPTIONS = list(MODEL_TYPES.keys())
DATA_PATH = BASE_DIR / "dataset" / "kc_house_data.csv"

st.set_page_config(page_title="House Price Prediction", layout="wide")

st.markdown(
    """
    <style>
    body {
        background: #f7fbff;
    }
    .stButton>button {
        background-color: #0b7285;
        color: white;
        border-radius: 10px;
    }
    .stAlert {
        border-radius: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("House Price Prediction")
st.markdown("A simple house price predictor with a clean beginner layout.")

sidebar = st.sidebar
sidebar.header("Input Features")
selected_model = sidebar.selectbox("Choose model", MODEL_OPTIONS, index=0)

with sidebar.form(key="property_form"):
    bedrooms = sidebar.slider("Bedrooms", 1, 10, 3)
    bathrooms = sidebar.number_input("Bathrooms", 0.0, 10.0, 2.0, step=0.25)
    sqft_living = sidebar.number_input("Living Sqft", 300, 15000, 2000)
    sqft_lot = sidebar.number_input("Lot Sqft", 100, 100000, 7500)
    floors = sidebar.select_slider("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    waterfront = sidebar.selectbox("Waterfront", [0, 1])
    condition = sidebar.slider("Condition", 1, 5, 3)
    grade = sidebar.slider("Grade", 1, 13, 7)
    yr_built = sidebar.slider("Year Built", 1900, 2026, 1970)
    yr_renovated = sidebar.number_input("Year Renovated", 0, 2026, 0, step=1)
    submit = st.form_submit_button("Predict")

selected_model_path = BASE_DIR / "models" / MODEL_TYPES[selected_model]
model_metrics = None

if not selected_model_path.exists() and DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    df = clean_data(df)
    X, y = get_features_target(df)
    _, model_metrics = train_and_save_model(
        X,
        y,
        model_type=selected_model,
        model_path=selected_model_path,
    )
    sidebar.success(f"{selected_model} trained successfully.")

cols = st.columns(3)
cols[0].metric("Selected model", selected_model)
cols[1].metric("Model status", "Ready" if selected_model_path.exists() else "Missing")
if model_metrics:
    cols[2].metric("Training RMSE", f"${model_metrics['rmse']:,.0f}")

st.markdown("---")

if submit:
    if not selected_model_path.exists():
        st.error("The selected model is not available. Please check the dataset and model selection.")
    else:
        features = {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": waterfront,
            "condition": condition,
            "grade": grade,
            "yr_built": yr_built,
            "yr_renovated": yr_renovated,
        }
        try:
            prediction = predict_price(features, model_path=selected_model_path)
            price = float(prediction[0])
            st.subheader("Predicted Price")
            st.markdown(
                f"<div style='background:#ffffff; border-radius:18px; padding:20px; box-shadow:0 12px 28px rgba(0,0,0,0.08);'><h1 style='margin:0; color:#0b7285;'>${price:,.0f}</h1><p style='margin:8px 0 0 0; color:#475569;'>Estimated house value</p></div>",
                unsafe_allow_html=True,
            )
        except Exception as err:
            st.error(f"Prediction error: {err}")

if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    df = clean_data(df)
    avg_price = df["price"].mean()
    st.markdown("---")
    st.subheader("Market Summary")
    st.metric("Average Price", f"${avg_price:,.0f}")
    st.markdown("### Market graphs")
    chart_cols = st.columns(2)
    with chart_cols[0]:
        plot_price_distribution(df)
    with chart_cols[1]:
        plot_average_price_by_grade(df)
else:
    st.info("Dataset missing. Add kc_house_data.csv to dataset/ to enable metrics.")
