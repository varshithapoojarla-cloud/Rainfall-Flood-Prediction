
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

st.set_page_config(
    page_title="Rainfall & Flood Prediction",
    page_icon="🌧️",
    layout="wide"
)

# Blue and White Theme
st.markdown("""
<style>
.stApp {
    background-color: #f0f7ff;
}
h1, h2, h3 {
    color: #123c69;
}
[data-testid="stSidebar"] {
    background-color: #dceeff;
}
.stButton > button {
    background-color: #1565c0;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}
.stButton > button:hover {
    background-color: #0d47a1;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# File names
HISTORY_FILE = "prediction_history.csv"

# Login session
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# Load model
@st.cache_resource
def load_model():
    return joblib.load("flood_model.pkl")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("rainfall_data.csv")

# Save prediction history
def save_prediction(rainfall, temperature, humidity, risk):

    new_record = pd.DataFrame([{
        "Date and Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Rainfall (mm)": rainfall,
        "Temperature (C)": temperature,
        "Humidity (%)": humidity,
        "Flood Risk": risk
    }])

    if os.path.exists(HISTORY_FILE):
        old_data = pd.read_csv(HISTORY_FILE)
        updated_data = pd.concat(
            [old_data, new_record],
            ignore_index=True
        )
    else:
        updated_data = new_record

    updated_data.to_csv(HISTORY_FILE, index=False)

# LOGIN PAGE
if not st.session_state.logged_in:

    st.title("🌧️ Rainfall and Flood Risk Prediction")
    st.write("Machine Learning Based Flood Risk Monitoring System")
    st.divider()

    st.subheader("🔐 User Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Invalid Username or Password")

    st.info("Demo Login: admin | Password: 1234")

else:

    model = load_model()
    data = load_data()

    st.title("🌧️ Rainfall and Flood Risk Dashboard")
    st.write("Machine Learning Based Flood Risk Monitoring System")
    st.divider()

    # Navigation
    st.sidebar.title("🌧️ Navigation")

    page = st.sidebar.radio(
        "Select Page",
        [
            "Dashboard",
            "Flood Prediction",
            "Rainfall Analysis",
            "Dataset",
            "Prediction History"
        ]
    )

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    # DASHBOARD
    if page == "Dashboard":

        st.header("📊 Project Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(data))
        col2.metric(
            "Maximum Rainfall",
            f"{data['Rainfall'].max()} mm"
        )
        col3.metric(
            "Average Rainfall",
            f"{data['Rainfall'].mean():.1f} mm"
        )

        st.subheader("Rainfall Overview")
        st.line_chart(data["Rainfall"])

    # FLOOD PREDICTION
    elif page == "Flood Prediction":

        st.header("🌦️ Flood Risk Prediction")

        rainfall = st.number_input(
            "Rainfall (mm)", 0.0, 1000.0, 50.0
        )

        temperature = st.number_input(
            "Temperature (°C)", -10.0, 60.0, 28.0
        )

        humidity = st.number_input(
            "Humidity (%)", 0.0, 100.0, 70.0
        )

        if st.button("Predict Flood Risk"):

            input_data = pd.DataFrame(
                [[rainfall, temperature, humidity]],
                columns=[
                    "Rainfall",
                    "Temperature",
                    "Humidity"
                ]
            )

            prediction = int(model.predict(input_data)[0])

            risk_levels = {
                0: "Low",
                1: "Moderate",
                2: "High"
            }

            risk = risk_levels[prediction]

            # Display result
            st.subheader("Prediction Result")

            st.write(f"Rainfall: {rainfall} mm")
            st.write(f"Temperature: {temperature} °C")
            st.write(f"Humidity: {humidity}%")

            if risk == "High":
                st.error(f"🚨 Flood Risk: {risk}")
            elif risk == "Moderate":
                st.warning(f"⚠️ Flood Risk: {risk}")
            else:
                st.success(f"✅ Flood Risk: {risk}")

            # Save prediction
            save_prediction(
                rainfall,
                temperature,
                humidity,
                risk
            )

            st.success("Prediction saved in History!")

            # Risk chart
            st.subheader("📊 Flood Risk Visualization")

            risk_data = pd.DataFrame({
                "Risk Level": ["Low", "Moderate", "High"],
                "Value": [
                    1 if prediction == 0 else 0,
                    1 if prediction == 1 else 0,
                    1 if prediction == 2 else 0
                ]
            })

            st.bar_chart(
                risk_data.set_index("Risk Level")
            )

    # RAINFALL ANALYSIS
    elif page == "Rainfall Analysis":

        st.header("📈 Rainfall Data Analysis")

        st.subheader("Rainfall History")
        st.line_chart(data["Rainfall"])

        st.subheader("Temperature Analysis")
        st.line_chart(data["Temperature"])

        st.subheader("Humidity Analysis")
        st.line_chart(data["Humidity"])

    # DATASET
    elif page == "Dataset":

        st.header("📋 Rainfall Dataset")

        st.dataframe(data, use_container_width=True)

        st.download_button(
            "Download Dataset",
            data=data.to_csv(index=False),
            file_name="rainfall_data.csv",
            mime="text/csv"
        )

    # PREDICTION HISTORY
    elif page == "Prediction History":

        st.header("🕒 Prediction History")

        if os.path.exists(HISTORY_FILE):

            history = pd.read_csv(HISTORY_FILE)

            st.metric(
                "Total Predictions",
                len(history)
            )

            st.dataframe(
                history,
                use_container_width=True
            )

            st.download_button(
                "Download Prediction History",
                history.to_csv(index=False),
                file_name="prediction_history.csv",
                mime="text/csv"
            )

        else:
            st.info(
                "No prediction history available. "
                "Make your first prediction!"
            )

    # FOOTER
    st.divider()

    st.caption(
        "Rainfall and Flood Risk Prediction Using Machine Learning"
    )

    st.caption(
        "Educational prototype. Real-world flood warnings require "
        "validation using reliable historical rainfall and flood data."
    )

