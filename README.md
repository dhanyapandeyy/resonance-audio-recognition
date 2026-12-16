# Résonance 🎵

> Shazam-style instrument recognition using audio fingerprinting.

Résonance listens to a musical instrument being played — live via microphone or from an audio file — and identifies which instrument it is using the same FFT-based fingerprinting technique that powers Shazam.

## How it works

1. **FFT** — the audio is broken into short windows and transformed into frequency space using a Short-Time Fourier Transform (STFT)
2. **Peak finding** — the loudest frequency peaks in each time frame are extracted (a "constellation map")
3. **Hashing** — pairs of peaks are hashed into compact fingerprints
4. **Matching** — fingerprints are looked up in a SQLite database of pre-computed instrument samples

## Supported instruments

| Family     | Instruments                              |
|------------|------------------------------------------|
| Woodwind   | Bass clarinet, Flute, Saxophone          |
| Brass      | French horn, Trombone, Trumpet           |
| String     | Cello, Double bass, Guitar, Violin       |
| Percussion | Snare drum, Tambourine                   |

## Setup

```bash
# Install dependencies
pip3 install -r requirements.txt

# Build the fingerprint database (run once)
python3 build_database.py

# Launch the app
python3 main.py
```

## Project structure

```
resonance/
├── main.py               # entry point
├── build_database.py     # fingerprint all samples → SQLite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── data/
│   └── instrument_fingerprints.db
└── src/
    ├── app.py            # PyQt5 main window
    ├── audio.py          # microphone capture
    ├── fingerprint.py    # FFT + peak finding + hashing
    ├── database.py       # SQLite queries
    └── widgets.py        # waveform + spectrogram widgets
```

## Running with Docker

Docker lets you run Résonance on any machine without installing Python or dependencies manually.

**Mac setup (one-time):**
```bash
# Install Docker Desktop from https://docker.com
# Install XQuartz (needed to show GUI windows from Docker on Mac)
brew install --cask xquartz
# Open XQuartz, go to Preferences → Security → tick "Allow connections from network clients"
# Then log out and back in
```

**Run the app:**
```bash
cd resonance

# Allow Docker to access your display
xhost +localhost

# Build and run
docker-compose up --build
```

**Build the database inside Docker:**
```bash
docker-compose run resonance python3 build_database.py
```

**Stop the container:**
```bash
docker-compose down
```

## Tech stack

- **Python 3.11**
- **PyQt5** — GUI and audio capture
- **NumPy** — FFT and signal processing
- **librosa** — MP3 decoding for database building
- **SQLite** — fingerprint storage
- **Docker** — containerised deployment
