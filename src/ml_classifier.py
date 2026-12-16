"""
src/ml_classifier.py
─────────────────────
Option A — Classical ML instrument classifier.

Pipeline:
  audio (float32 numpy array)
    → extract MFCC features (13 numbers per frame, averaged)
    → Random Forest classifier predicts instrument + confidence

Two main functions used by the rest of the app:
  train_classifier()  — reads MP3s, extracts features, trains + saves model
  predict()           — loads saved model, predicts instrument from audio

The model is saved to: data/ml_model.pkl
"""

import os
import pickle
import numpy as np
import librosa

# ── Paths ────────────────────────────────────────────────────────────────────

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "ml_model.pkl")
SAMPLE_RATE = 22050

INSTRUMENT_FOLDERS = {
    "woodwind_instruments":   ["bass clarinet", "flute", "saxophone"],
    "brass_instruments":      ["french horn", "trombone", "trumpet"],
    "string_instruments":     ["cello", "double bass", "guitar", "violin"],
    "Percussion_instruments": ["snare drum", "tambourine"],
}


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract MFCC features from an audio clip.

    MFCC = Mel Frequency Cepstral Coefficients.
    These 13 numbers capture the "timbre" (tone colour) of a sound —
    the quality that makes a violin sound different from a trumpet
    even when playing the same note.

    Returns a 1D array of 39 numbers:
      - 13 MFCC means   (average value of each coefficient over time)
      - 13 MFCC stds    (how much each coefficient varies — captures dynamics)
      - 13 delta MFCCs  (how fast the MFCCs are changing — captures articulation)
    """
    # Compute 13 MFCC coefficients across all time frames
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

    # Delta = rate of change of MFCCs (1st derivative over time)
    mfcc_delta = librosa.feature.delta(mfcc)

    # Summarise each coefficient over the whole clip: mean + std
    features = np.concatenate([
        np.mean(mfcc,       axis=1),   # 13 numbers
        np.std(mfcc,        axis=1),   # 13 numbers
        np.mean(mfcc_delta, axis=1),   # 13 numbers
    ])
    # Total: 39 features per audio clip

    return features


# ── Training ─────────────────────────────────────────────────────────────────

def train_classifier(downloads_path: str, progress_callback=None) -> dict:
    """
    Walk through all instrument MP3 folders, extract features,
    train a Random Forest classifier, and save it to disk.

    progress_callback(message: str) — optional, called with status updates

    Returns a dict with training results:
      {accuracy, n_samples, n_classes, class_names, report}
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, accuracy_score

    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    X = []  # feature vectors
    y = []  # labels (instrument names)

    log("Extracting MFCC features from MP3 files...")

    for folder_name, instruments in INSTRUMENT_FOLDERS.items():
        for instrument in instruments:
            instr_path = os.path.join(downloads_path, folder_name, instrument)
            if not os.path.isdir(instr_path):
                log(f"  [SKIP] {instr_path}")
                continue

            mp3_files = [f for f in os.listdir(instr_path) if f.endswith(".mp3")]
            if not mp3_files:
                continue

            for mp3 in mp3_files:
                mp3_path = os.path.join(instr_path, mp3)
                try:
                    audio, sr = librosa.load(mp3_path, sr=SAMPLE_RATE, mono=True)
                    features  = extract_features(audio, sr)
                    X.append(features)
                    y.append(instrument)
                except Exception as e:
                    log(f"  [ERROR] {mp3}: {e}")

            log(f"  {instrument}: {len(mp3_files)} files")

    if len(X) == 0:
        raise ValueError("No audio files found — check your Downloads folder path")

    X = np.array(X)
    y = np.array(y)

    log(f"\nTotal samples: {len(X)} across {len(set(y))} instruments")
    log("Encoding labels...")

    # LabelEncoder converts string labels ("violin") to integers (8)
    # so scikit-learn can work with them
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split: 80% for training, 20% for testing
    # This lets us measure accuracy on data the model never saw during training
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    log(f"Training on {len(X_train)} samples, testing on {len(X_test)}...")

    # Random Forest: an ensemble of 300 decision trees
    # Each tree learns slightly different rules, then they vote
    # n_estimators=300  → 300 trees (more = more accurate but slower)
    # random_state=42   → makes results reproducible
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,       # let trees grow as deep as needed
        min_samples_split=2,
        random_state=42,
        n_jobs=-1             # use all CPU cores for training
    )
    clf.fit(X_train, y_train)

    log("Evaluating model...")
    y_pred   = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred, target_names=le.classes_)

    log(f"\nAccuracy: {accuracy * 100:.1f}%")
    log(report)

    # Save model + label encoder together so we can load them later
    model_data = {
        "classifier":   clf,
        "label_encoder": le,
        "feature_names": ["mfcc_mean", "mfcc_std", "delta_mean"],
        "n_mfcc":        13,
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)

    log(f"\nModel saved to {MODEL_PATH}")

    return {
        "accuracy":    accuracy,
        "n_samples":   len(X),
        "n_classes":   len(le.classes_),
        "class_names": list(le.classes_),
        "report":      report,
    }


# ── Prediction ───────────────────────────────────────────────────────────────

def predict(audio: np.ndarray, sr: int = SAMPLE_RATE) -> list[tuple[str, float]]:
    """
    Predict instrument from audio using the trained ML model.

    Returns list of (instrument_name, confidence_percent) sorted best first.
    e.g. [("violin", 78.3), ("cello", 14.2), ("guitar", 4.1), ...]
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "ML model not found — run 'Train ML Model' first in the app"
        )

    with open(MODEL_PATH, "rb") as f:
        model_data = pickle.load(f)

    clf = model_data["classifier"]
    le  = model_data["label_encoder"]

    # Extract the same features we used during training
    features = extract_features(audio, sr).reshape(1, -1)

    # predict_proba returns a probability for each class
    # e.g. [0.02, 0.03, 0.78, 0.14, ...] — one per instrument
    probabilities = clf.predict_proba(features)[0]

    # Pair each probability with its instrument name
    results = [
        (le.classes_[i], round(float(p) * 100, 1))
        for i, p in enumerate(probabilities)
    ]

    # Sort by confidence, highest first
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def model_exists() -> bool:
    return os.path.exists(MODEL_PATH)
