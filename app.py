import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Load model and scaler
# -------------------------------
st.title("🌾 Yield Value Prediction App")
st.write("Predict the 'Value' based on crop and region data using the trained model.")

model = joblib.load("model_compressed.pkl")
scaler = joblib.load("scaler.pkl")

st.sidebar.header("Input Mode")
input_mode = st.sidebar.radio("Select Input Type:", ["Manual Input", "Upload CSV"])

# -------------------------------
# Manual Input Section
# -------------------------------
if input_mode == "Manual Input":
    st.subheader("Enter the input values:")

    Domain_Code = st.text_input("Domain Code (e.g., QC)")
    Domain = st.text_input("Domain (e.g., Crops)")
    Area_Code = st.number_input("Area Code (e.g., 356)", min_value=0, value=356)
    Area = st.text_input("Area (e.g., India)")
    Element_Code = st.number_input("Element Code (e.g., 22001)", min_value=0, value=22001)
    Element = st.text_input("Element (e.g., Yield)")
    Item_Code = st.number_input("Item Code (e.g., 15)", min_value=0, value=15)
    Item = st.text_input("Item (e.g., Wheat)")
    Year_Code = st.number_input("Year Code (e.g., 2020)", min_value=1900, max_value=2100, value=2020)
    Year = st.number_input("Year (e.g., 2020)", min_value=1900, max_value=2100, value=2020)
    Unit = st.text_input("Unit (e.g., hg/ha)")

    # Prepare DataFrame (same columns as training)
    input_data = pd.DataFrame({
        "Domain Code": [Domain_Code],
        "Domain": [Domain],
        "Area Code": [Area_Code],
        "Area": [Area],
        "Element Code": [Element_Code],
        "Element": [Element],
        "Item Code": [Item_Code],
        "Item": [Item],
        "Year Code": [Year_Code],
        "Year": [Year],
        "Unit": [Unit]
    })

    st.write("### Input Data Preview:")
    st.dataframe(input_data)

    if st.button("Predict Value"):
        # Encode categorical columns
        for col in input_data.select_dtypes(include='object').columns:
            le = LabelEncoder()
            input_data[col] = le.fit_transform(input_data[col])

        # Scale numeric data
        scaled_data = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(scaled_data)[0]
        st.success(f"🌿 Predicted Value: **{prediction:.2f}**")

# -------------------------------
# CSV Upload Section
# -------------------------------
else:
    st.subheader("Upload a CSV File")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### Uploaded Data Preview:")
        st.dataframe(df.head())

        # Encode categorical columns
        for col in df.select_dtypes(include='object').columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

        # Scale and predict
        scaled_df = scaler.transform(df)
        df["Predicted Value"] = model.predict(scaled_df)

        st.write("### ✅ Predictions:")
        st.dataframe(df)

        # Option to download
        csv_out = df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Predictions CSV", csv_out, "predictions.csv", "text/csv")

st.markdown("---")
st.caption("Developed by Vinotha 🌸 | Model: Random Forest Regressor")
