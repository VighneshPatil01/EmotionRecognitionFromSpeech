from pathlib import Path
from src.audio.preprocessing import audio_to_mfcc

# RAVDESS filename emotion codes
RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}

def load_ravdess(root: str | Path):
    """Read RAVDESS WAV files. Returns MFCCs, labels, and actor IDs."""
    root = Path(root)
    paths = sorted(root.rglob("*.wav"))
    if not paths:
        raise FileNotFoundError(
            f"No .wav files found under {root}. Extract the RAVDESS audio dataset into data/raw/."
        )
    features, labels, actors = [], [], []
    failures = []
    for path in paths:
        parts = path.stem.split("-")
        if len(parts) != 7 or parts[0] != "03":
            continue
        emotion = RAVDESS_EMOTIONS.get(parts[2])
        if emotion is None:
            continue
        actor = parts[6]
        try:
            features.append(audio_to_mfcc(path))
            labels.append(emotion)
            actors.append(actor)
        except Exception as exc:
            failures.append(f"{path}: {exc}")
    if not features:
        raise ValueError("No valid RAVDESS speech recordings were processed.")
    if failures:
        print(f"Warning: skipped {len(failures)} unreadable files.")
    return features, labels, actors
