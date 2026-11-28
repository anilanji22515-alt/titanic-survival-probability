"""White-themed Python Streamlit frontend for Titanic survival probability prediction."""

import os
import joblib
import pandas as pd
import streamlit as st
from train_model import FEATURES, train_and_save

MODEL_PATH = "titanic_logistic_model.pkl"


@st.cache_resource
def load_model():
    """Load the trained Logistic Regression pipeline, training it if missing."""
    if not os.path.exists(MODEL_PATH):
        train_and_save()
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(
        page_title="Titanic Survival Probability",
        layout="centered",
    )

    # Enforce pure white color theme across all UI elements
    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
        [data-testid="stSidebar"], .main, .block-container {
            background-color: #FFFFFF !important;
            color: #111111 !important;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        input, select {
            background-color: #FFFFFF !important;
            color: #111111 !important;
            border: 1px solid #D1D5DB !important;
        }
        .stButton > button {
            background-color: #FFFFFF !important;
            color: #111111 !important;
            border: 1px solid #111111 !important;
            border-radius: 6px;
            padding: 0.5rem 1.25rem;
            font-weight: 600;
        }
        .stButton > button:hover {
            background-color: #F9FAFB !important;
            border-color: #000000 !important;
        }
        .result-card {
            background-color: #FFFFFF;
            border: 1px solid #D1D5DB;
            border-radius: 8px;
            padding: 1.25rem;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Titanic Survival Probability Predictor")
    st.write(
        "Enter passenger details below to estimate survival probability using the Logistic Regression model."
    )

    model = load_model()

    pclass_label = st.selectbox(
        "Passenger Class",
        options=["1st Class (1)", "2nd Class (2)", "3rd Class (3)"],
        index=2,
    )
    pclass_map = {"1st Class (1)": 1, "2nd Class (2)": 2, "3rd Class (3)": 3}
    pclass = pclass_map[pclass_label]

    age = st.number_input("Age (years)", min_value=0.0, max_value=100.0, value=28.0, step=1.0)
    fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    gender = st.selectbox("Gender", options=["Male", "Female"], index=0)
    sex = 0 if gender == "Male" else 1

    if st.button("Predict Survival Probability"):
        input_df = pd.DataFrame(
            [{"Pclass": pclass, "Age": age, "Fare": fare, "Sex": sex}],
            columns=FEATURES,
        )
        prob = float(model.predict_proba(input_df)[0][1])
        pred = int(model.predict(input_df)[0])
        outcome = "Survived" if pred == 1 else "Did Not Survive"

        st.markdown(
            f"""
            <div class="result-card">
                <h3 style="margin-top:0; color:#111111;">Prediction Result</h3>
                <p style="font-size:1.1rem; margin-bottom:0.4rem;">
                    <strong>Survival Probability:</strong> {prob * 100:.2f}%
                </p>
                <p style="font-size:1.0rem; margin-bottom:0;">
                    <strong>Predicted Outcome:</strong> {outcome}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
