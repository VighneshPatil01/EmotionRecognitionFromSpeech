import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.dataset_loader import load_ravdess
from src.models.emotion_cnn import build_model

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "figures"

def main():
    tf.keras.utils.set_random_seed(42)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading RAVDESS speech audio and extracting MFCC features...")
    X, labels, actors = load_ravdess(DATA_DIR)
    X = np.asarray(X, dtype=np.float32)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    groups = np.asarray(actors)

    # Split by actor to reduce speaker leakage between train and test.
    first_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_val_idx, test_idx = next(first_split.split(X, y, groups))
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=43)
    train_rel, val_rel = next(second_split.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx]))
    train_idx = train_val_idx[train_rel]
    val_idx = train_val_idx[val_rel]

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    print(f"Samples: train={len(y_train)}, validation={len(y_val)}, test={len(y_test)}")
    print(f"Classes: {list(encoder.classes_)}")

    model = build_model(X_train.shape[1:], len(encoder.classes_))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_DIR / "emotion_cnn.keras", monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=50, batch_size=32, callbacks=callbacks, verbose=1
    )

    probabilities = model.predict(X_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    report = classification_report(
        y_test, predictions, labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "class_names": encoder.classes_.tolist(),
        "split": "GroupShuffleSplit by actor; test and validation speakers held out",
        "sample_counts": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)}
    }
    (ROOT / "reports" / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODEL_DIR / "metadata.json").write_text(json.dumps({"class_names": encoder.classes_.tolist()}, indent=2), encoding="utf-8")

    plt.figure(figsize=(10, 8))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d",
                xticklabels=encoder.classes_, yticklabels=encoder.classes_, cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("RAVDESS Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Training History")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "training_loss.png", dpi=160)
    plt.close()

    print(f"Test accuracy: {metrics['accuracy']:.3f}")
    print(f"Saved model: {MODEL_DIR / 'emotion_cnn.keras'}")
    print(f"Saved metrics: {ROOT / 'reports' / 'evaluation_metrics.json'}")

if __name__ == "__main__":
    main()
