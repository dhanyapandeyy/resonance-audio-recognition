"""
build_database.py
─────────────────
Run this ONCE to fingerprint all instrument MP3s and store them in SQLite.

    python3 build_database.py

Expects this folder layout inside ~/Downloads:
    woodwind_instruments/flute/        *.mp3
    woodwind_instruments/saxophone/    *.mp3
    brass_instruments/trumpet/         *.mp3
    string_instruments/violin/         *.mp3
    Percussion_instruments/snare drum/ *.mp3
    ... etc.

Creates: data/instrument_fingerprints.db
"""

import os
import librosa
from src.database    import setup_db, insert_instrument, insert_fingerprints
from src.fingerprint import compute_fingerprints

DOWNLOADS = os.path.expanduser("~/Downloads")
SAMPLE_RATE = 22050

INSTRUMENT_FOLDERS = {
    "woodwind_instruments":   ["bass clarinet", "flute", "saxophone"],
    "brass_instruments":      ["french horn", "trombone", "trumpet"],
    "string_instruments":     ["cello", "double bass", "guitar", "violin"],
    "Percussion_instruments": ["snare drum", "tambourine"],
}


def main():
    print("Setting up database...")
    setup_db()

    total_fps = 0

    for folder_name, instruments in INSTRUMENT_FOLDERS.items():
        family = folder_name.replace("_instruments", "").replace("_", " ").strip()

        for instrument in instruments:
            instr_path = os.path.join(DOWNLOADS, folder_name, instrument)

            if not os.path.isdir(instr_path):
                print(f"  [SKIP] Not found: {instr_path}")
                continue

            mp3_files = [f for f in os.listdir(instr_path) if f.endswith(".mp3")]
            if not mp3_files:
                print(f"  [SKIP] No MP3s in: {instr_path}")
                continue

            instrument_id = insert_instrument(instrument, family)
            instr_fps     = 0

            for mp3 in mp3_files:
                mp3_path = os.path.join(instr_path, mp3)
                try:
                    audio, sr = librosa.load(mp3_path, sr=SAMPLE_RATE, mono=True)
                    fps       = compute_fingerprints(audio)
                    insert_fingerprints(instrument_id, fps)
                    instr_fps += len(fps)
                    print(f"  {instrument}/{mp3}: {len(fps):,} fingerprints")
                except Exception as e:
                    print(f"  [ERROR] {mp3}: {e}")

            total_fps += instr_fps
            print(f"  → {instrument} total: {instr_fps:,} fingerprints\n")

    print("─" * 50)
    print(f"Done! {total_fps:,} total fingerprints stored.")
    print("\nInstruments in database:")
    from src.database import get_all_instruments
    for name, family in get_all_instruments():
        print(f"  {family:12s}  {name}")


if __name__ == "__main__":
    main()
