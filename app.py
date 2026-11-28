"""Dimmed Titanic-themed Python Streamlit frontend with color-coded results and Web Audio sound effects."""

import base64
import os
import time
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from train_model import FEATURES, train_and_save

MODEL_PATH = "titanic_logistic_model.pkl"
BG_IMAGE_PATH = os.path.join("assets", "titanic_bg.jpg")


@st.cache_resource
def load_model():
    """Load the trained Logistic Regression pipeline, training it if missing."""
    if not os.path.exists(MODEL_PATH):
        train_and_save()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_base64_image(image_path: str) -> str:
    """Read a local image file and return its base64-encoded string."""
    if not os.path.exists(image_path):
        return ""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def inject_feature_sound_listener():
    """Attach a Web Audio API listener in the parent DOM for feature selection sounds."""
    components.html(
        """
        <script>
        (function() {
            const parentDoc = window.parent.document;
            const parentWin = window.parent;

            function getAudioCtx() {
                if (!parentWin._titanicAudioCtx) {
                    const AudioCtx = parentWin.AudioContext || parentWin.webkitAudioContext;
                    if (AudioCtx) {
                        parentWin._titanicAudioCtx = new AudioCtx();
                    }
                }
                if (parentWin._titanicAudioCtx && parentWin._titanicAudioCtx.state === "suspended") {
                    parentWin._titanicAudioCtx.resume();
                }
                return parentWin._titanicAudioCtx;
            }

            function playSelectSound() {
                const nowMs = Date.now();
                if (parentWin._lastSelectSound && nowMs - parentWin._lastSelectSound < 120) {
                    return;
                }
                parentWin._lastSelectSound = nowMs;
                const ctx = getAudioCtx();
                if (!ctx) return;

                const t = ctx.currentTime;
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = "triangle";
                osc.frequency.setValueAtTime(520, t);
                osc.frequency.exponentialRampToValueAtTime(780, t + 0.08);

                gain.gain.setValueAtTime(0.18, t);
                gain.gain.exponentialRampToValueAtTime(0.001, t + 0.11);

                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(t);
                osc.stop(t + 0.12);
            }

            if (!parentWin._titanicListenersAttached) {
                parentWin._titanicListenersAttached = true;

                parentDoc.addEventListener("click", function(e) {
                    const target = e.target;
                    if (!target) return;
                    if (
                        target.closest('[role="option"]') ||
                        target.closest('button[data-testid="stNumberInputStepUp"]') ||
                        target.closest('button[data-testid="stNumberInputStepDown"]') ||
                        target.closest('div[data-baseweb="select"]')
                    ) {
                        playSelectSound();
                    }
                }, true);

                parentDoc.addEventListener("change", function(e) {
                    const target = e.target;
                    if (target && (target.tagName === "INPUT" || target.tagName === "SELECT")) {
                        playSelectSound();
                    }
                }, true);
            }
        })();
        </script>
        """,
        height=0,
    )


def play_outcome_sound(survived: bool, nonce: float):
    """Play a winning fanfare when survived=True or a crash sound when survived=False."""
    if survived:
        js = f"""
        <script>
        // nonce: {nonce}
        (function() {{
            const parentWin = window.parent;
            const AudioCtx = parentWin.AudioContext || parentWin.webkitAudioContext;
            if (!AudioCtx) return;
            if (!parentWin._titanicAudioCtx) {{
                parentWin._titanicAudioCtx = new AudioCtx();
            }}
            const ctx = parentWin._titanicAudioCtx;
            if (ctx.state === "suspended") ctx.resume();

            const notes = [523.25, 659.25, 783.99, 1046.50]; // C5, E5, G5, C6
            notes.forEach((freq, idx) => {{
                const t = ctx.currentTime + idx * 0.11;
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = "triangle";
                osc.frequency.setValueAtTime(freq, t);

                const dur = idx === notes.length - 1 ? 0.5 : 0.18;
                gain.gain.setValueAtTime(0.001, t);
                gain.gain.linearRampToValueAtTime(0.28, t + 0.02);
                gain.gain.exponentialRampToValueAtTime(0.001, t + dur);

                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(t);
                osc.stop(t + dur + 0.02);
            }});
        }})();
        </script>
        """
    else:
        js = f"""
        <script>
        // nonce: {nonce}
        (function() {{
            const parentWin = window.parent;
            const AudioCtx = parentWin.AudioContext || parentWin.webkitAudioContext;
            if (!AudioCtx) return;
            if (!parentWin._titanicAudioCtx) {{
                parentWin._titanicAudioCtx = new AudioCtx();
            }}
            const ctx = parentWin._titanicAudioCtx;
            if (ctx.state === "suspended") ctx.resume();

            const t = ctx.currentTime;

            // 1. Crash noise burst
            const bufferSize = ctx.sampleRate * 0.8;
            const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
            const data = buffer.getChannelData(0);
            for (let i = 0; i < bufferSize; i++) {{
                data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (ctx.sampleRate * 0.22));
            }}
            const noise = ctx.createBufferSource();
            noise.buffer = buffer;

            const filter = ctx.createBiquadFilter();
            filter.type = "lowpass";
            filter.frequency.setValueAtTime(1400, t);
            filter.frequency.exponentialRampToValueAtTime(120, t + 0.75);

            const noiseGain = ctx.createGain();
            noiseGain.gain.setValueAtTime(0.45, t);
            noiseGain.gain.exponentialRampToValueAtTime(0.001, t + 0.8);

            noise.connect(filter);
            filter.connect(noiseGain);
            noiseGain.connect(ctx.destination);
            noise.start(t);

            // 2. Deep descending impact thud
            const osc = ctx.createOscillator();
            const oscGain = ctx.createGain();
            osc.type = "sawtooth";
            osc.frequency.setValueAtTime(150, t);
            osc.frequency.exponentialRampToValueAtTime(34, t + 0.75);

            oscGain.gain.setValueAtTime(0.32, t);
            oscGain.gain.exponentialRampToValueAtTime(0.001, t + 0.8);

            osc.connect(oscGain);
            oscGain.connect(ctx.destination);
            osc.start(t);
            osc.stop(t + 0.82);
        }})();
        </script>
        """
    components.html(js, height=0)


def main():
    st.set_page_config(
        page_title="Titanic Survival Probability",
        layout="centered",
    )

    bg_b64 = get_base64_image(BG_IMAGE_PATH)
    bg_css = (
        f'background-image: linear-gradient(rgba(6, 12, 22, 0.62), rgba(6, 12, 22, 0.74)), '
        f'url("data:image/jpeg;base64,{bg_b64}");'
        if bg_b64
        else "background: linear-gradient(135deg, #0A1220 0%, #16243B 100%);"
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
            background-color: rgba(0, 0, 0, 0) !important;
        }}
        .block-container {{
            background-color: rgba(10, 18, 32, 0.58) !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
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
        p, .stMarkdown p {{
            color: #F8FAFC !important;
            font-size: 1.15rem !important;
            font-weight: 700 !important;
        }}
        label, [data-testid="stWidgetLabel"] p {{
            color: #FFFFFF !important;
            font-size: 1.18rem !important;
            font-weight: 700 !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        input, select {{
            background-color: rgba(15, 23, 42, 0.88) !important;
            color: #FFFFFF !important;
            font-size: 1.12rem !important;
            font-weight: 700 !important;
            border: 1px solid rgba(255, 255, 255, 0.35) !important;
            border-radius: 8px !important;
        }}
        .stButton > button {{
            background-color: rgba(255, 255, 255, 0.95) !important;
            color: #0F172A !important;
            border: 2px solid #FFFFFF !important;
            border-radius: 8px !important;
            padding: 0.65rem 1.5rem !important;
            font-size: 1.2rem !important;
            font-weight: 800 !important;
            margin-top: 0.6rem !important;
            width: 100%;
        }}
        .stButton > button:hover {{
            background-color: #E2E8F0 !important;
            color: #000000 !important;
        }}
        .result-card-survived {{
            background-color: rgba(22, 163, 74, 0.88);
            border: 2px solid #4ADE80;
            border-radius: 10px;
            padding: 1.4rem;
            margin-top: 1.25rem;
            color: #FFFFFF;
        }}
        .result-card-not-survived {{
            background-color: rgba(220, 38, 38, 0.88);
            border: 2px solid #F87171;
            border-radius: 10px;
            padding: 1.4rem;
            margin-top: 1.25rem;
            color: #FFFFFF;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    inject_feature_sound_listener()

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
        survived = pred == 1
        outcome = "Survived" if survived else "Did Not Survive"
        card_class = "result-card-survived" if survived else "result-card-not-survived"

        st.markdown(
            f"""
            <div class="{card_class}">
                <h2 style="margin-top:0; color:#FFFFFF; font-size:1.65rem; font-weight:800;">
                    Prediction Result
                </h2>
                <p style="font-size:1.35rem; font-weight:800; margin-bottom:0.5rem; color:#FFFFFF;">
                    Survival Probability: {prob * 100:.2f}%
                </p>
                <p style="font-size:1.35rem; font-weight:800; margin-bottom:0; color:#FFFFFF;">
                    Predicted Outcome: {outcome}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        play_outcome_sound(survived=survived, nonce=time.time())


if __name__ == "__main__":
    main()
