import numpy as np
from src.audio.preprocessing import waveform_to_mfcc, N_MFCC, MAX_FRAMES, SAMPLE_RATE

def test_waveform_to_mfcc_has_fixed_shape():
    audio = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    features = waveform_to_mfcc(audio)
    assert features.shape == (N_MFCC, MAX_FRAMES)
    assert np.isfinite(features).all()
