
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(
    page_title="CyberShield AI | SOC Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}
[data-testid="stMetric"] {
    background-color: #151f32;
    border: 1px solid #263750;
    padding: 18px;
    border-radius: 12px;
}
div[data-testid="stMetricValue"] {
    color: #38bdf8;
}
h1, h2, h3 {
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("cybersecurity_model.pkl")

try:
    saved_data = load_model()
    model = saved_data["model"]
    features = saved_data["features"]
except Exception as e:
    st.error(f"Model could not be loaded: {e}")
    st.stop()

# Sidebar
st.sidebar.title("🛡️ CyberShield AI")
st.sidebar.caption("AI-Powered Network Threat Analysis")
st.sidebar.divider()
st.sidebar.success("Model loaded successfully")
st.sidebar.info("Detection scope: BENIGN vs DDoS")
st.sidebar.markdown("**Algorithm:** Decision Tree")
st.sidebar.markdown("**Dataset:** CICIDS2017")

# Main heading
st.title("🛡️ CyberShield AI")
st.subheader("Network Security Operations Center")
st.caption("Machine Learning Based DDoS Traffic Detection")

st.divider()

uploaded_file = st.file_uploader(
    "Upload network traffic CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload your network traffic CSV file to start threat analysis.")

    st.markdown("### System Overview")
    col1, col2, col3 = st.columns(3)

    col1.metric("Detection Model", "Decision Tree")
    col2.metric("Attack Type", "DDoS")
    col3.metric("Model Status", "Ready")

    st.warning(
        "This dashboard analyzes uploaded CSV traffic data. "
        "It does not monitor live network traffic."
    )

else:
    try:
        df = pd.read_csv(uploaded_file, low_memory=False)
        df.columns = df.columns.str.strip()

        missing_features = [
            feature for feature in features if feature not in df.columns
        ]

        if missing_features:
            st.error(
                "Uploaded CSV is missing required model features: "
                + ", ".join(missing_features[:10])
            )
            st.stop()

        # Prepare input data
        X = df[features].copy()
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        # Model predictions
        predictions = model.predict(X)

        # Attack probability, if supported
        attack_confidence = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X)
            classes = list(model.classes_)

            if 1 in classes:
                attack_confidence = probabilities[:, classes.index(1)] * 100

        # Build results
        results = df.copy()

        results["Prediction"] = np.where(
            predictions == 1,
            "DDoS Attack",
            "Benign"
        )

        results["Risk Level"] = np.where(
            predictions == 1,
            "HIGH",
            "LOW"
        )

        if attack_confidence is not None:
            results["DDoS Confidence (%)"] = np.round(
                attack_confidence, 2
            )

        total = len(results)
        attack_count = int(np.sum(predictions == 1))
        benign_count = int(np.sum(predictions == 0))

        attack_percentage = (
            attack_count / total * 100 if total else 0
        )

        benign_percentage = (
            benign_count / total * 100 if total else 0
        )

        # Overview metrics
        st.markdown("## Security Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Traffic Records", f"{total:,}")
        c2.metric("Normal Traffic", f"{benign_count:,}")
        c3.metric("DDoS Threats", f"{attack_count:,}")
        c4.metric("Threat Percentage", f"{attack_percentage:.2f}%")

        st.divider()

        # Charts
        st.markdown("## Traffic Analysis")

        left, right = st.columns(2)

        with left:
            traffic_chart = pd.DataFrame({
                "Traffic Type": ["Benign", "DDoS Attack"],
                "Records": [benign_count, attack_count]
            })

            fig = px.pie(
                traffic_chart,
                names="Traffic Type",
                values="Records",
                hole=0.55,
                title="Network Traffic Distribution"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e5e7eb"
            )

            st.plotly_chart(fig, use_container_width=True)

        with right:
            count_chart = pd.DataFrame({
                "Traffic Type": ["Benign", "DDoS Attack"],
                "Percentage": [benign_percentage, attack_percentage]
            })

            fig2 = px.bar(
                count_chart,
                x="Traffic Type",
                y="Percentage",
                title="Traffic Percentage",
                text_auto=".2f"
            )

            fig2.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                font_color="#e5e7eb",
                yaxis_title="Percentage (%)"
            )

            st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # Threat alerts
        st.markdown("## 🚨 Threat Detection Center")

        threats = results[results["Prediction"] == "DDoS Attack"]

        if len(threats) > 0:
            st.error(
                f"{len(threats):,} records classified as potential DDoS traffic."
            )

            display_columns = [
                col for col in [
                    "Prediction",
                    "Risk Level",
                    "DDoS Confidence (%)"
                ] if col in threats.columns
            ]

            st.dataframe(
                threats[display_columns].head(20),
                use_container_width=True
            )
        else:
            st.success("No records were classified as DDoS attacks.")

        st.divider()

        # Feature importance
        st.markdown("## 🧠 Model Feature Importance")

        try:
            classifier = model.steps[-1][1]

            if hasattr(classifier, "feature_importances_"):
                importance = pd.DataFrame({
                    "Feature": features,
                    "Importance": classifier.feature_importances_
                }).sort_values(
                    "Importance", ascending=False
                ).head(10)

                fig3 = px.bar(
                    importance.sort_values("Importance"),
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top 10 Features Used by the Decision Tree"
                )

                fig3.update_layout(
                    paper_bgcolor="#0b1120",
                    plot_bgcolor="#0b1120",
                    font_color="#e5e7eb"
                )

                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("Feature importance is not available for this model.")

        except Exception:
            st.info("Could not display feature importance for this model.")

        st.divider()

        # All predictions
        st.markdown("## 📋 All Traffic Predictions")

        st.dataframe(
            results[["Prediction", "Risk Level"]].head(100),
            use_container_width=True
        )

        # Download report
        csv_report = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Complete Security Report",
            data=csv_report,
            file_name="cybersecurity_threat_report.csv",
            mime="text/csv"
        )

        st.caption(
            "Predictions are generated by the trained Decision Tree model. "
            "HIGH and LOW are simple labels based on the model's binary output."
        )

    except Exception as e:
        st.error(f"An error occurred during analysis: {e}")

st.divider()
st.caption("CyberShield AI | Academic Project | CICIDS2017 Dataset")
