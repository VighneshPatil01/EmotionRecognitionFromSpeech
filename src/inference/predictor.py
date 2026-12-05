import json
import numpy as np
from pathlib import Path

def load_metadata(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)

def predict_emotion(model, mfcc, class_names):
    batch = np.expand_dims(mfcc, axis=0)
    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    ranked = sorted(zip(class_names, probabilities.tolist()), key=lambda item: item[1], reverse=True)
    return class_names[index], ranked
