
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from tensorflow.keras.models import load_model

# =====================================
# 1. Application Configuration
# =====================================

st.set_page_config(
    page_title="CyberGuard - Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "cyberguard_models"

FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate"
]

NUMERICAL_COLUMNS = [
    col for col in FEATURE_COLUMNS
    if col not in ["protocol_type", "service", "flag"]
]

# =====================================
# 2. Load Saved Components
# =====================================

@st.cache_resource
def load_cyberguard():
    model = load_model(
        MODEL_DIR / "cyberguard_selective.keras"
    )

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    return model, preprocessor, scaler


model, preprocessor, scaler = load_cyberguard()


def predict_traffic(X):
    encoded = preprocessor.transform(X)
    scaled = scaler.transform(encoded)

    probabilities = model.predict(
        scaled, verbose=0
    ).ravel()

    predictions = (probabilities >= 0.5).astype(int)

    return probabilities, predictions


# =====================================
# 3. Session State
# =====================================

if "sim_running" not in st.session_state:
    st.session_state.sim_running = False

if "sim_index" not in st.session_state:
    st.session_state.sim_index = 0

if "sim_results" not in st.session_state:
    st.session_state.sim_results = []

if "sim_data" not in st.session_state:
    st.session_state.sim_data = None


# =====================================
# 4. Application Interface
# =====================================

st.title("🛡️ CyberGuard")
st.subheader("Network Intrusion Detection System")

st.write(
    "Analyze network traffic using a Deep Neural Network "
    "trained on the NSL-KDD dataset."
)

st.info(
    "CyberGuard classifies network traffic records "
    "as NORMAL or ATTACK."
)

mode = st.radio(
    "Select Analysis Mode",
    ["CSV Analysis", "Live Simulation"],
    horizontal=True
)

# =====================================
# 5. Upload Network Traffic
# =====================================

uploaded_file = st.file_uploader(
    "Upload Network Traffic CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in data.columns
        ]

        if missing_columns:
            st.error("Missing required columns:")
            st.write(missing_columns)

        elif data.empty:
            st.warning("The uploaded CSV file is empty.")

        else:
            X = data[FEATURE_COLUMNS].copy()

            for col in NUMERICAL_COLUMNS:
                X[col] = pd.to_numeric(
                    X[col], errors="coerce"
                )

            if X.isnull().any().any():
                st.error(
                    "The dataset contains missing or invalid values."
                )

            else:
                st.success(
                    f"Dataset loaded successfully: {len(X):,} records"
                )

                st.subheader("Uploaded Dataset")
                st.dataframe(
                    data.head(),
                    use_container_width=True
                )

                # =====================================
                # 6. CSV Analysis Mode
                # =====================================

                if mode == "CSV Analysis":

                    if st.button(
                        "🔍 Analyze Traffic",
                        type="primary",
                        key="csv_analyze"
                    ):

                        with st.spinner(
                            "Analyzing network traffic..."
                        ):
                            probabilities, predictions = (
                                predict_traffic(X)
                            )

                        results = data.copy()

                        results["Attack_Probability"] = probabilities

                        results["Prediction"] = [
                            "ATTACK" if p == 1 else "NORMAL"
                            for p in predictions
                        ]

                        total = len(results)
                        attacks = int((predictions == 1).sum())
                        normal = total - attacks

                        st.success(
                            "Traffic analysis completed!"
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric("Total Records", total)
                        col2.metric("Attacks Detected", attacks)
                        col3.metric("Normal Records", normal)

                        st.subheader("Detection Results")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        csv_output = results.to_csv(
                            index=False
                        ).encode("utf-8-sig")

                        st.download_button(
                            "📥 Download Analysis Results",
                            data=csv_output,
                            file_name="cyberguard_results.csv",
                            mime="text/csv"
                        )

                # =====================================
                # 7. Live Simulation Mode
                # =====================================

                else:

                    st.subheader("⚡ Live Traffic Simulation")

                    st.write(
                        "Process network traffic records gradually "
                        "and monitor predictions as they appear."
                    )

                    batch_size = st.slider(
                        "Records processed per second",
                        min_value=1,
                        max_value=20,
                        value=5
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        if st.button(
                            "▶ Start Simulation",
                            type="primary"
                        ):
                            st.session_state.sim_data = (
                                X.reset_index(drop=True).copy()
                            )
                            st.session_state.sim_index = 0
                            st.session_state.sim_results = []
                            st.session_state.sim_running = True

                    with col2:
                        if st.button("⏸ Pause"):
                            st.session_state.sim_running = False

                    with col3:
                        if st.button("⏹ Stop / Reset"):
                            st.session_state.sim_running = False
                            st.session_state.sim_index = 0
                            st.session_state.sim_results = []
                            st.session_state.sim_data = None

                    # =====================================
                    # 8. Automatic Simulation Updates
                    # =====================================

                    @st.fragment(run_every=1)
                    def simulation_display():

                        sim_data = st.session_state.sim_data

                        if sim_data is None:
                            st.info(
                                "Press Start Simulation to begin."
                            )
                            return

                        total = len(sim_data)

                        if (
                            st.session_state.sim_running
                            and st.session_state.sim_index < total
                        ):

                            start = st.session_state.sim_index

                            end = min(
                                start + batch_size,
                                total
                            )

                            batch = sim_data.iloc[start:end]

                            probabilities, predictions = (
                                predict_traffic(batch)
                            )

                            for i, probability, prediction in zip(
                                range(start, end),
                                probabilities,
                                predictions
                            ):

                                st.session_state.sim_results.append({
                                    "Record": i + 1,
                                    "Attack_Probability": round(
                                        float(probability), 4
                                    ),
                                    "Prediction": (
                                        "ATTACK"
                                        if prediction == 1
                                        else "NORMAL"
                                    )
                                })

                            st.session_state.sim_index = end

                            if end >= total:
                                st.session_state.sim_running = False

                        results = pd.DataFrame(
                            st.session_state.sim_results
                        )

                        processed = st.session_state.sim_index

                        attacks = 0
                        normal = 0

                        if not results.empty:
                            attacks = int(
                                (results["Prediction"] == "ATTACK").sum()
                            )
                            normal = int(
                                (results["Prediction"] == "NORMAL").sum()
                            )

                        st.divider()

                        c1, c2, c3 = st.columns(3)

                        c1.metric("Processed Records", processed)
                        c2.metric("Attacks Detected", attacks)
                        c3.metric("Normal Records", normal)

                        progress = (
                            processed / total if total > 0 else 0
                        )

                        st.progress(progress)

                        st.caption(
                            f"Progress: {processed:,} / {total:,} "
                            f"({progress:.1%})"
                        )

                        if st.session_state.sim_running:
                            st.info("Simulation is running...")

                        elif processed >= total and total > 0:
                            st.success(
                                "Simulation completed successfully!"
                            )

                        elif processed > 0:
                            st.warning("Simulation paused.")

                        if not results.empty:

                            st.subheader("Live Detection Results")

                            st.dataframe(
                                results.tail(50),
                                use_container_width=True
                            )

                            csv_output = results.to_csv(
                                index=False
                            ).encode("utf-8-sig")

                            st.download_button(
                                "📥 Download Simulation Results",
                                data=csv_output,
                                file_name="cyberguard_simulation_results.csv",
                                mime="text/csv",
                                key="simulation_download"
                            )

                    simulation_display()

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

else:
    st.warning(
        "Please upload a CSV file to start analysis."
    )


# =====================================
# 9. Footer
# =====================================

st.divider()

st.caption(
    "CyberGuard | Deep Learning Based Network Intrusion Detection"
)
