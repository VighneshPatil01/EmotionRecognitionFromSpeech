import streamlit as st
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.audio.preprocessing import audio_to_mfcc
from src.inference.predictor import load_metadata, predict_emotion

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "emotion_cnn.keras"
METADATA_PATH = ROOT / "models" / "metadata.json"

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️", layout="centered")
st.title("🎙️ Emotion Recognition from Speech")
st.write("Upload a speech recording to estimate its emotion using an MFCC-based CNN.")
st.warning("Educational demonstration only. A model prediction is not a reliable measurement of someone's true feelings and must not be used for consequential decisions.")

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.info("The trained model is not available yet. First place the RAVDESS dataset in `data/raw/` and run `python train.py` in the VS Code terminal.")
    st.code("pip install -r requirements.txt\npython train.py\nstreamlit run app.py", language="bash")
    st.stop()

uploaded = st.file_uploader("Upload WAV audio", type=["wav"])
if uploaded:
    st.audio(uploaded, format="audio/wav")
    if st.button("Predict emotion", type="primary"):
        try:
            audio_bytes = uploaded.getvalue()
            model = tf.keras.models.load_model(MODEL_PATH)
            metadata = load_metadata(METADATA_PATH)
            features = audio_to_mfcc(audio_bytes)
            label, probabilities = predict_emotion(model, features, metadata["class_names"])
            st.subheader(f"Estimated emotion: {label.title()}")
            st.caption("Class probabilities are model estimates, not calibrated certainty.")
            for name, probability in probabilities:
                st.write(f"**{name.title()}** — {probability:.1%}")
                st.progress(float(probability))
        except Exception as exc:
            st.error(f"Could not process this audio: {exc}")
