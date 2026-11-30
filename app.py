"""Dim Titanic-themed Python Streamlit frontend with sound effects and bold typography."""

import base64
import os
import sys
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sound_effects import (
    generate_crash_sound_b64,
    generate_select_sound_b64,
    generate_win_sound_b64,
)

try:
    from train_model import FEATURES, train_and_save
except ModuleNotFoundError:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    FEATURES = ["Pclass", "Age", "Fare", "Sex"]

    def train_and_save(
        data_path: str = os.path.join(BASE_DIR, "preprocessed_titanic.csv"),
        model_path: str = os.path.join(BASE_DIR, "titanic_logistic_model.pkl"),
    ) -> None:
        df = pd.read_csv(data_path)
        X, y = df[FEATURES], df["Survived"]
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, model_path)


MODEL_PATH = os.path.join(BASE_DIR, "titanic_logistic_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "preprocessed_titanic.csv")
BG_IMAGE_PATH = os.path.join(BASE_DIR, "assets", "titanic_bg.jpg")


@st.cache_resource
def load_model():
    """Load the trained Logistic Regression pipeline, training it if missing."""
    if not os.path.exists(MODEL_PATH):
        train_and_save(data_path=DATA_PATH, model_path=MODEL_PATH)
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_sounds() -> dict[str, str]:
    """Pre-generate base64 WAV sound effects once."""
    return {
        "select": generate_select_sound_b64(),
        "win": generate_win_sound_b64(),
        "crash": generate_crash_sound_b64(),
    }


@st.cache_data
def load_bg_base64() -> str:
    """Load the dim Titanic ship background image as base64."""
    if not os.path.exists(BG_IMAGE_PATH):
        return ""
    with open(BG_IMAGE_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def play_sound(sound_b64: str) -> None:
    """Play a base64-encoded WAV sound effect cleanly in the browser."""
    uid = int(time.time() * 1000)
    html = (
        f"<!-- {uid} -->"
        f'<audio autoplay style="display:none;">'
        f'<source src="data:audio/wav;base64,{sound_b64}" type="audio/wav">'
        f"</audio>"
    )
    components.html(html, height=0)


def render_feature_impact_charts(model, input_df: pd.DataFrame) -> None:
    """Render global and passenger-specific feature impact charts using Matplotlib."""
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["classifier"]
    coefs = clf.coef_[0]
    z_vals = scaler.transform(input_df)[0]
    contributions = z_vals * coefs

    display_names = ["Passenger Class", "Age", "Fare", "Gender"]

    # 1. Passenger-specific feature impact (log-odds contribution)
    fig1, ax1 = plt.subplots(figsize=(6.8, 3.4), facecolor="#0F172A")
    ax1.set_facecolor("#0F172A")
    colors1 = ["#22C55E" if v >= 0 else "#EF4444" for v in contributions]
    bars1 = ax1.barh(display_names, contributions, color=colors1, height=0.55)
    ax1.axvline(0, color="#FFFFFF", linewidth=1.0)
    ax1.set_title(
        "Your Input: Feature Impact on Survival Odds",
        color="#FFFFFF",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel(
        "Log-Odds Contribution (+ Increases Survival, - Decreases Survival)",
        color="#E2E8F0",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.tick_params(colors="#FFFFFF", labelsize=10.5)
    for label in ax1.get_yticklabels() + ax1.get_xticklabels():
        label.set_fontweight("bold")
    for spine in ax1.spines.values():
        spine.set_color("#475569")
    ax1.grid(axis="x", color="#334155", alpha=0.5)
    pad1 = max(0.35, float(max(abs(contributions))) * 0.25)
    ax1.set_xlim(min(contributions) - pad1, max(contributions) + pad1)
    for bar, val in zip(bars1, contributions):
        off = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax1.text(
            val + off,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            color="#FFFFFF",
            fontsize=10,
            fontweight="bold",
        )
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    # 2. Global model feature importance (standardized coefficients)
    fig2, ax2 = plt.subplots(figsize=(6.8, 3.4), facecolor="#0F172A")
    ax2.set_facecolor("#0F172A")
    colors2 = ["#22C55E" if v >= 0 else "#EF4444" for v in coefs]
    bars2 = ax2.barh(display_names, coefs, color=colors2, height=0.55)
    ax2.axvline(0, color="#FFFFFF", linewidth=1.0)
    ax2.set_title(
        "Overall Model Feature Importance (Standardized Weights)",
        color="#FFFFFF",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel(
        "Standardized Logistic Regression Coefficient",
        color="#E2E8F0",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.tick_params(colors="#FFFFFF", labelsize=10.5)
    for label in ax2.get_yticklabels() + ax2.get_xticklabels():
        label.set_fontweight("bold")
    for spine in ax2.spines.values():
        spine.set_color("#475569")
    ax2.grid(axis="x", color="#334155", alpha=0.5)
    ax2.set_xlim(min(coefs) - 0.35, max(coefs) + 0.35)
    for bar, val in zip(bars2, coefs):
        off = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax2.text(
            val + off,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            color="#FFFFFF",
            fontsize=10,
            fontweight="bold",
        )
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


def main():
    st.set_page_config(
        page_title="Titanic Survival Probability",
        layout="centered",
    )

    bg_b64 = load_bg_base64()
    bg_css = (
        f'background-image: linear-gradient(rgba(8, 12, 22, 0.58), rgba(8, 12, 22, 0.68)), '
        f'url("data:image/jpeg;base64,{bg_b64}");'
        if bg_b64
        else "background-color: #0B1120;"
    )

    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"] {{
            {bg_css}
            background-size: cover !important;
            background-position: center !important;
            background-attachment: fixed !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .block-container {{
            background: rgba(10, 15, 28, 0.58) !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            border-radius: 14px !important;
            padding: 2.2rem 2rem !important;
            margin-top: 2rem !important;
            backdrop-filter: blur(4px);
        }}
        h1, .stTitle, [data-testid="stHeading"] h1 {{
            color: #FFFFFF !important;
            font-size: 2.5rem !important;
            font-weight: 800 !important;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.75);
            margin-bottom: 0.4rem !important;
        }}
        .subtitle-text {{
            color: #FFFFFF !important;
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            margin-bottom: 1.5rem !important;
        }}
        [data-testid="stWidgetLabel"] p {{
            color: #FFFFFF !important;
            font-size: 1.18rem !important;
            font-weight: 800 !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        input, select {{
            background-color: rgba(15, 23, 42, 0.85) !important;
            color: #FFFFFF !important;
            font-size: 1.12rem !important;
            font-weight: 700 !important;
            border: 1px solid rgba(255, 255, 255, 0.35) !important;
            border-radius: 8px !important;
        }}
        .stButton > button {{
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 2px solid #FFFFFF !important;
            border-radius: 8px !important;
            padding: 0.7rem 1.75rem !important;
            font-size: 1.2rem !important;
            font-weight: 800 !important;
            margin-top: 0.75rem !important;
            width: 100%;
        }}
        .stButton > button:hover {{
            background-color: #E2E8F0 !important;
            color: #020617 !important;
        }}
        .result-card-survived {{
            background-color: rgba(22, 163, 74, 0.92);
            border: 2px solid #4ADE80;
            border-radius: 12px;
            padding: 1.4rem 1.5rem;
            margin-top: 1.25rem;
            color: #FFFFFF;
        }}
        .result-card-not-survived {{
            background-color: rgba(220, 38, 38, 0.92);
            border: 2px solid #F87171;
            border-radius: 12px;
            padding: 1.4rem 1.5rem;
            margin-top: 1.25rem;
            color: #FFFFFF;
        }}
        .result-title {{
            margin-top: 0;
            margin-bottom: 0.6rem;
            color: #FFFFFF !important;
            font-size: 1.55rem !important;
            font-weight: 800 !important;
        }}
        .result-metric {{
            font-size: 1.3rem !important;
            font-weight: 800 !important;
            margin-bottom: 0.35rem;
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Titanic Survival Probability Predictor")
    st.markdown(
        '<p class="subtitle-text">Enter passenger details below to estimate survival probability using the Logistic Regression model.</p>',
        unsafe_allow_html=True,
    )

    model = load_model()
    sounds = get_sounds()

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

    current_inputs = (pclass, age, fare, gender)
    if "prev_inputs" not in st.session_state:
        st.session_state["prev_inputs"] = current_inputs
        feature_changed = False
    else:
        feature_changed = st.session_state["prev_inputs"] != current_inputs
        st.session_state["prev_inputs"] = current_inputs

    col1, col2 = st.columns(2)
    with col1:
        predict_clicked = st.button("Predict Survival Probability")
    with col2:
        impact_clicked = st.button("Feature Impact")

    if "show_feature_impact" not in st.session_state:
        st.session_state["show_feature_impact"] = False
    if impact_clicked:
        st.session_state["show_feature_impact"] = True

    input_df = pd.DataFrame(
        [{"Pclass": pclass, "Age": age, "Fare": fare, "Sex": sex}],
        columns=FEATURES,
    )

    if predict_clicked:
        prob = float(model.predict_proba(input_df)[0][1])
        pred = int(model.predict(input_df)[0])

        if pred == 1:
            outcome = "Survived"
            card_class = "result-card-survived"
            play_sound(sounds["win"])
        else:
            outcome = "Did Not Survive"
            card_class = "result-card-not-survived"
            play_sound(sounds["crash"])

        st.markdown(
            f"""
            <div class="{card_class}">
                <div class="result-title">Prediction Result</div>
                <div class="result-metric">Survival Probability: {prob * 100:.2f}%</div>
                <div class="result-metric" style="margin-bottom:0;">Predicted Outcome: {outcome}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif impact_clicked or feature_changed:
        play_sound(sounds["select"])

    if st.session_state["show_feature_impact"]:
        st.markdown(
            '<h3 style="color:#FFFFFF; font-weight:800; margin-top:1.25rem;">Feature Impact Charts</h3>',
            unsafe_allow_html=True,
        )
        render_feature_impact_charts(model, input_df)


if __name__ == "__main__":
    main()
