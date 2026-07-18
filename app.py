import streamlit as st
import pandas as pd
import joblib

# Page Config
st.set_page_config(
    page_title="Wine Classification Dashboard",
    page_icon="🍷",
    layout="wide"
)

# Load Model
model = joblib.load("pca_model.pkl")

st.title("🍷 Wine Classification using PCA")
st.markdown("Enter the wine details below and click **Predict**.")

# Sidebar Inputs
st.sidebar.header("Wine Features")

alcohol = st.sidebar.number_input("Alcohol", 10.0, 20.0, 13.5)
malic_acid = st.sidebar.number_input("Malic Acid", 0.5, 6.0, 2.0)
ash = st.sidebar.number_input("Ash", 1.0, 4.0, 2.4)
alcalinity = st.sidebar.number_input("Alcalinity of Ash", 10.0, 35.0, 20.0)
magnesium = st.sidebar.number_input("Magnesium", 70.0, 170.0, 100.0)
phenols = st.sidebar.number_input("Total Phenols", 0.5, 5.0, 2.5)
flavanoids = st.sidebar.number_input("Flavanoids", 0.0, 6.0, 2.0)
non_flavanoids = st.sidebar.number_input("Nonflavanoid Phenols", 0.0, 1.0, 0.3)
proanthocyanins = st.sidebar.number_input("Proanthocyanins", 0.0, 4.0, 1.5)
color = st.sidebar.number_input("Color Intensity", 1.0, 15.0, 5.0)
hue = st.sidebar.number_input("Hue", 0.4, 2.0, 1.0)
od = st.sidebar.number_input("OD280/OD315", 1.0, 5.0, 3.0)
proline = st.sidebar.number_input("Proline", 200.0, 1700.0, 800.0)

data = pd.DataFrame([[alcohol, malic_acid, ash, alcalinity, magnesium,
                      phenols, flavanoids, non_flavanoids,
                      proanthocyanins, color, hue, od, proline]],
columns=[
'alcohol','malic_acid','ash','alcalinity_of_ash','magnesium',
'total_phenols','flavanoids','nonflavanoid_phenols',
'proanthocyanins','color_intensity','hue',
'od280/od315_of_diluted_wines','proline'
])

st.subheader("Input Data")
st.dataframe(data)

if st.button("🔍 Predict"):
    prediction = model.predict(data)[0]

    classes = {
        0: "Wine Class 0 🍷",
        1: "Wine Class 1 🍇",
        2: "Wine Class 2 🍾"
    }

    st.success(f"Prediction: **{classes[prediction]}**")