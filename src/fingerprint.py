"""
src/fingerprint.py
──────────────────
Shazam-style audio fingerprinting.

Pipeline:
  raw PCM (float32)
    → STFT spectrogram
    → local peak detection (constellation map)
    → hash pairs of peaks → fingerprint list

Each fingerprint is a tuple: (hash: int, time_bin: int, freq_bin: int)
"""

import hashlib
import numpy as np


# ── Constants ────────────────────────────────────────────────────────────────

HOP_LENGTH     = 512    # STFT hop in samples
N_FFT          = 2048   # STFT window size
FREQ_WINDOW    = 10     # peak neighbourhood: ± bins in frequency
TIME_WINDOW    = 5      # peak neighbourhood: ± frames in time
THRESHOLD_DB   = -60    # ignore bins quieter than this (dB)
FAN_OUT        = 15     # how many future peaks each anchor pairs with
TIME_DELTA_MAX = 100    # max frame distance between anchor and target peak


# ── Core functions ───────────────────────────────────────────────────────────

def compute_spectrogram(audio: np.ndarray) -> np.ndarray:
    """
    Short-Time Fourier Transform → dB spectrogram.
    Returns array of shape (freq_bins, time_bins), values in dB (max = 0).
    """
    frames = []
    window = np.hanning(N_FFT)
    for start in range(0, len(audio) - N_FFT, HOP_LENGTH):
        frame    = audio[start:start + N_FFT] * window
        spectrum = np.abs(np.fft.rfft(frame))
        frames.append(spectrum)

    if not frames:
        return np.array([])

    S    = np.array(frames).T                        # (freq_bins, time_bins)
    S_db = 20 * np.log10(np.maximum(S, 1e-10))
    S_db -= S_db.max()                               # normalise: max = 0 dB
    return S_db


def find_peaks(S_db: np.ndarray) -> list[tuple[int, int]]:
    """
    Find local maxima in the spectrogram.
    A bin is a peak if it's the loudest in its (FREQ_WINDOW × TIME_WINDOW) neighbourhood.
    Returns list of (time_bin, freq_bin).
    """
    if S_db.size == 0:
        return []

    n_freqs, n_times = S_db.shape
    peaks = []

    for t in range(TIME_WINDOW, n_times - TIME_WINDOW):
        for f in range(FREQ_WINDOW, n_freqs - FREQ_WINDOW):
            val = S_db[f, t]
            if val < THRESHOLD_DB:
                continue
            neighbourhood = S_db[
                f - FREQ_WINDOW : f + FREQ_WINDOW,
                t - TIME_WINDOW : t + TIME_WINDOW
            ]
            if val == neighbourhood.max():
                peaks.append((t, f))

    return peaks


def hash_peaks(peaks: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """
    Pair each peak (anchor) with nearby future peaks (targets).
    Hash the pair → fingerprint.
    Returns list of (hash, time_bin, freq_bin).
    """
    fingerprints = []

    for i, (t1, f1) in enumerate(peaks):
        end = min(i + 1 + FAN_OUT, len(peaks))
        for j in range(i + 1, end):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt <= 0 or dt > TIME_DELTA_MAX:
                continue
            raw = f"{f1}|{f2}|{dt}"
            h   = int(hashlib.sha1(raw.encode()).hexdigest(), 16) % (2 ** 32)
            fingerprints.append((h, t1, f1))

    return fingerprints


def compute_fingerprints(audio: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Full pipeline: audio → fingerprints.
    This is the main function called by both build_database.py and the app.
    """
    S_db  = compute_spectrogram(audio)
    peaks = find_peaks(S_db)
    return hash_peaks(peaks)
