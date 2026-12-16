"""
train_ml_model.py
─────────────────
Run this once to train the ML classifier on your instrument MP3s.

    python3 train_ml_model.py

This is separate from build_database.py — that one builds the
fingerprint database (signal processing approach).
This one trains a Random Forest using MFCC features (ML approach).

Output: data/ml_model.pkl
"""

import os
from src.ml_classifier import train_classifier

DOWNLOADS = os.path.expanduser("~/Downloads")


def main():
    print("=" * 55)
    print("  Résonance — ML Classifier Training")
    print("=" * 55)
    print(f"Looking for MP3s in: {DOWNLOADS}\n")

    try:
        results = train_classifier(DOWNLOADS)

        print("\n" + "=" * 55)
        print(f"  Training complete!")
        print(f"  Accuracy:    {results['accuracy'] * 100:.1f}%")
        print(f"  Samples:     {results['n_samples']}")
        print(f"  Instruments: {results['n_classes']}")
        print("=" * 55)
        print("\nInstruments learned:")
        for name in sorted(results["class_names"]):
            print(f"  • {name}")

    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure your instrument folders are in ~/Downloads")


if __name__ == "__main__":
    main()
