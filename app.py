import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
# -------------------------------
# Page config
# -------------------------------
st.set_page_config(layout="wide")
st.title("⚙️ AI4I 2020 Predictive Maintenance Dashboard")

# -------------------------------
# Data Loading
# -------------------------------
st.sidebar.header("📂 Upload your CSV")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

@st.cache_data
def load_data(file_path):
    if file_path is None:
        return None  # No file uploaded

    df = pd.read_csv(file_path)

    # Clean column names
    df.columns = df.columns.str.strip().str.replace(r'[\[\]]', '', regex=True)
    df.columns = df.columns.str.replace(' ', '_', regex=True)

    # Feature engineering
    if "Process_temperature_K" in df.columns and "Air_temperature_K" in df.columns:
        df["temperature_diff"] = df["Process_temperature_K"] - df["Air_temperature_K"]
    if "Rotational_speed_rpm" in df.columns and "Torque_Nm" in df.columns:
        df["Power"] = (2 * np.pi * df["Rotational_speed_rpm"] * df["Torque_Nm"]) / 60

    return df

df = load_data(uploaded_file)

if df is None:
    st.warning("Please upload a CSV file to proceed.")
else:
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)

    # -------------------------------
    # Exploratory Data Analysis
    # -------------------------------
    st.subheader("📈 Exploratory Data Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.write("Machine Type Distribution")
        plt.figure(figsize=(6,4))
        sns.countplot(x="Type", data=df)
        st.pyplot(plt.gcf())

    with col2:
        st.write("Failure vs Non-Failure")
        plt.figure(figsize=(6,4))
        sns.countplot(x="Machine_failure", data=df)
        st.pyplot(plt.gcf())

    # Correlation Heatmap
    st.write("Correlation Heatmap")
    numeric_df = df.select_dtypes(include='number')
    plt.figure(figsize=(10,8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    st.pyplot(plt.gcf())

    # -------------------------------
    # Machine Learning Model
    # -------------------------------
    st.subheader("🤖 Model Training")

    y = df["Machine_failure"]
    X_raw = df.drop(["Machine_failure", "Product_ID", "UDI"], axis=1, errors='ignore')
    X = pd.get_dummies(X_raw, columns=['Type'], drop_first=False)
    X = X.drop(['TWF','HDF','PWF','OSF','RNF'], axis=1, errors='ignore')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    st.write("**Accuracy:**", f"{accuracy_score(y_test, y_pred):.4f}")
    st.write("**Confusion Matrix:**")
    st.code(confusion_matrix(y_test, y_pred))

    trained_features = X_train.columns.tolist()

    # -------------------------------
    # Interactive Prediction (Button)
    # -------------------------------
    st.subheader("🔮 Predict Machine Failure")
    col1, col2 = st.columns(2)

    with col1:
        air_temp = st.number_input("Air_temperature_K", 180.0, 700.0, 298.0)
        process_temp = st.number_input("Process_temperature_K", 180.0, 700.0, 308.0)
        rot_speed = st.number_input("Rotational_speed_rpm", 500, 5000, 1500)
        torque = st.number_input("Torque_Nm", 0.0, 150.0, 40.0)

    with col2:
        tool_wear = st.number_input("Tool_wear_min", 0, 250, 10)
        machine_type = st.selectbox("Type", ['L','M','H'], index=1)

    # Prediction only runs when button is clicked
    if st.button("Get Prediction"):
        temperature_diff = process_temp - air_temp
        Power = (2 * np.pi * rot_speed * torque)/60

        # Input DataFrame
        input_dict = {
            "Air_temperature_K": air_temp,
            "Process_temperature_K": process_temp,
            "Rotational_speed_rpm": rot_speed,
            "Torque_Nm": torque,
            "Tool_wear_min": tool_wear,
            "temperature_diff": temperature_diff,
            "Power": Power,
            "Type_L": 0,
            "Type_M": 0,
            "Type_H": 0
        }
        input_dict[f"Type_{machine_type}"] = 1

        input_df = pd.DataFrame([input_dict])
        final_input = input_df.reindex(columns=trained_features, fill_value=0)

        prediction = model.predict(final_input)
        prediction_proba = model.predict_proba(final_input)

        if prediction[0] == 1:
            st.error(f"⚠️ MACHINE LIKELY TO FAIL! Probability: {prediction_proba[0][1]:.2f}")
        else:
            st.success(f"✅ Machine is healthy. Failure Probability: {prediction_proba[0][1]:.2f}")

    # Optional: Feature Importance
    if st.checkbox("Show Feature Importance"):
        importance_df = pd.DataFrame({'Feature': trained_features, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=False)

        st.dataframe(importance_df)
