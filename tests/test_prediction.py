import numpy as np
from src.inference.predictor import predict_emotion

class DummyModel:
    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 40, 130)
        return np.array([[0.1, 0.9]])

def test_prediction_returns_highest_class():
    label, ranked = predict_emotion(DummyModel(), np.zeros((40, 130)), ["sad", "happy"])
    assert label == "happy"
    assert ranked[0][0] == "happy"
