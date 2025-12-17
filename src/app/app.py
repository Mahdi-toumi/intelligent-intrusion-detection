import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go
import time

# Page Configuration
st.set_page_config(
    page_title="Intelligent IDS Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "xgboost_model.pkl")  # Default to XGBoost

@st.cache_resource
def load_resources():
    """Load model, scaler, and label encoder."""
    try:
        # Load Model
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
            
        # Load Encoder
        with open(os.path.join(PROCESSED_DIR, "label_encoder_attack_cat.pkl"), "rb") as f:
            le = pickle.load(f)
            
        # Load Test Data for Simulation
        test_df = pd.read_pickle(os.path.join(PROCESSED_DIR, "test_processed.pkl"))
        
        return model, le, test_df
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None, None

def simulate_stream(df, n_samples=1):
    """Randomly sample from the dataframe to simulate real-time traffic."""
    return df.sample(n_samples)

# Sidebar
st.sidebar.title("🛡️ IDS Control Panel")
st.sidebar.markdown("---")
st.sidebar.subheader("Settings")
refresh_rate = st.sidebar.slider("Refresh Rate (seconds)", 0.5, 5.0, 1.0)
n_traffic = st.sidebar.slider("Traffic Batch Size", 1, 50, 10)
run_simulation = st.sidebar.checkbox("Start Live Simulation", value=False)

# Main Dashboard
st.title("🛡️ Intelligent Intrusion Detection System")
st.markdown("Real-time monitoring of network traffic anomalies using **XGBoost**.")

# Load Data
model, le, test_df = load_resources()

if model is None:
    st.stop()

# Placeholders for live updates
col1, col2, col3 = st.columns(3)
with col1:
    kpi_total = st.empty()
with col2:
    kpi_normal = st.empty()
with col3:
    kpi_threats = st.empty()

chart_col1, chart_col2 = st.columns([2, 1])
with chart_col1:
    live_chart = st.empty()
with chart_col2:
    pie_chart = st.empty()

alert_box = st.empty()

# Initialize Session State
if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=["Timestamp", "Prediction", "Confidence"])
    st.session_state.total_count = 0
    st.session_state.threat_count = 0

# Simulation Loop
if run_simulation:
    while True:
        # 1. Get Traffic Sample
        batch = simulate_stream(test_df, n_traffic)
        
        # Prepare Features
        drop_cols = ['attack_cat', 'attack_cat_encoded', 'label']
        X_batch = batch.drop(columns=drop_cols)
        
        # 2. Predict
        # XGBoost predict gives classes directly
        y_pred = model.predict(X_batch)
        y_proba = model.predict_proba(X_batch)
        max_proba = np.max(y_proba, axis=1)
        
        # Decode classes
        pred_labels = le.inverse_transform(y_pred)
        
        # 3. Update Stats
        n_normal = np.sum(pred_labels == 'Normal')
        n_threats = len(batch) - n_normal
        
        st.session_state.total_count += len(batch)
        st.session_state.threat_count += n_threats
        
        # 4. Update History
        current_time = pd.Timestamp.now()
        new_rows = pd.DataFrame({
            "Timestamp": [current_time] * len(batch),
            "Prediction": pred_labels,
            "Confidence": max_proba
        })
        st.session_state.history = pd.concat([st.session_state.history, new_rows], ignore_index=True).tail(100)
        
        # 5. Render KPIs
        kpi_total.metric("Total Packets Scanned", st.session_state.total_count)
        kpi_normal.metric("Normal Traffic", st.session_state.total_count - st.session_state.threat_count)
        kpi_threats.metric("Threats Detected", st.session_state.threat_count, delta=n_threats, delta_color="inverse")
        
        # 6. Render Charts
        # Time series of threats
        hist = st.session_state.history
        hist["IsThreat"] = hist["Prediction"] != "Normal"
        
        # Line Chart (Threats over 'index' as proxy for time in this simple simulated loop)
        fig_line = px.line(hist.reset_index(), x="index", y="Confidence", color="Prediction", title="Traffic Confidence Stream")
        live_chart.plotly_chart(fig_line)
        
        # Pie Chart
        counts = hist["Prediction"].value_counts().reset_index()
        counts.columns = ["Type", "Count"]
        fig_pie = px.pie(counts, values="Count", names="Type", title="Distribution (Last 100)", hole=0.4)
        pie_chart.plotly_chart(fig_pie)
        
        # 7. Alerts
        threats = batch[pred_labels != 'Normal'].copy()
        if not threats.empty:
            threats["Predicted Type"] = pred_labels[pred_labels != 'Normal']
            threats["Confidence"] = max_proba[pred_labels != 'Normal']
            
            with alert_box.container():
                st.error(f"⚠️ DETECTION: {len(threats)} Threats Identified!")
                st.dataframe(threats[["Predicted Type", "Confidence"]].head())
        else:
            with alert_box.container():
                st.success("✅ System Secure. No anomalies detected.")
        
        time.sleep(refresh_rate)
else:
    st.info("Click 'Start Live Simulation' in the sidebar to begin monitoring.")
