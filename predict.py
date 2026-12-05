import argparse
from pathlib import Path
import tensorflow as tf
from src.audio.preprocessing import audio_to_mfcc
from src.inference.predictor import load_metadata, predict_emotion

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Predict emotion from a WAV speech recording.")
    parser.add_argument("audio", help="Path to a WAV file")
    args = parser.parse_args()
    model_path = ROOT / "models" / "emotion_cnn.keras"
    metadata_path = ROOT / "models" / "metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise SystemExit("Model not found. Place RAVDESS in data/raw/ and run `python train.py`.")
    model = tf.keras.models.load_model(model_path)
    metadata = load_metadata(metadata_path)
    mfcc = audio_to_mfcc(args.audio)
    label, ranked = predict_emotion(model, mfcc, metadata["class_names"])
    print(f"Predicted emotion: {label}")
    for name, probability in ranked:
        print(f"{name:12s} {probability:.2%}")

if __name__ == "__main__":
    main()
