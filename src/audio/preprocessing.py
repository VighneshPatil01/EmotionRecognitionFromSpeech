from io import BytesIO
import numpy as np
import librosa

SAMPLE_RATE = 22050
N_MFCC = 40
MAX_FRAMES = 130
DURATION_SECONDS = 3.0

def waveform_to_mfcc(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Convert waveform to a fixed-size MFCC matrix (40, 130)."""
    target_length = int(sr * DURATION_SECONDS)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]
    mfcc = librosa.feature.mfcc(y=y.astype(np.float32), sr=sr, n_mfcc=N_MFCC)
    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_FRAMES - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :MAX_FRAMES]
    return mfcc.astype(np.float32)

def audio_to_mfcc(source) -> np.ndarray:
    """Load audio from a file path or uploaded bytes and return MFCCs."""
    if isinstance(source, (bytes, bytearray)):
        y, sr = librosa.load(BytesIO(source), sr=SAMPLE_RATE, mono=True, duration=DURATION_SECONDS)
    else:
        y, sr = librosa.load(str(source), sr=SAMPLE_RATE, mono=True, duration=DURATION_SECONDS)
    if y.size == 0:
        raise ValueError("The audio file contains no readable samples.")
    return waveform_to_mfcc(y, sr)
