"""
src/audio.py
────────────
Microphone capture using PyQt5 QAudioInput.
Emits chunks of raw PCM data via a callback.

Usage:
    recorder = AudioRecorder(on_chunk=my_callback)
    recorder.start()
    recorder.stop()
    audio_np = recorder.get_audio()
"""

import numpy as np
from PyQt5.QtMultimedia import QAudioFormat, QAudioInput, QAudioDeviceInfo, QAudio
from PyQt5.QtCore import QByteArray

SAMPLE_RATE = 44100


class AudioRecorder:
    def __init__(self, on_chunk=None):
        """
        on_chunk: optional callback called whenever new audio data arrives.
                  Receives no arguments — call get_audio() to read accumulated data.
        """
        self.on_chunk    = on_chunk
        self.audio_input = None
        self.io_device   = None
        self._buffer     = QByteArray()
        self.is_recording = False

    def start(self) -> bool:
        """Start recording. Returns True on success."""
        fmt = QAudioFormat()
        fmt.setSampleRate(SAMPLE_RATE)
        fmt.setChannelCount(1)
        fmt.setSampleSize(16)
        fmt.setCodec("audio/pcm")
        fmt.setByteOrder(QAudioFormat.LittleEndian)
        fmt.setSampleType(QAudioFormat.SignedInt)

        info = QAudioDeviceInfo.defaultInputDevice()
        if not info.isFormatSupported(fmt):
            return False

        self._buffer.clear()
        self.audio_input = QAudioInput(fmt)
        self.audio_input.stateChanged.connect(self._on_state_changed)
        self.io_device = self.audio_input.start()

        if self.io_device is None:
            return False

        self.io_device.readyRead.connect(self._read_chunk)
        self.is_recording = True
        return True

    def stop(self):
        """Stop recording."""
        if self.io_device:
            try:
                self.io_device.readyRead.disconnect(self._read_chunk)
            except Exception:
                pass
            self.io_device = None

        if self.audio_input:
            self.audio_input.stop()
            self.audio_input = None

        self.is_recording = False

    def get_audio(self) -> np.ndarray:
        """Return all recorded audio as a float32 numpy array normalised to [-1, 1]."""
        if self._buffer.isEmpty():
            return np.array([], dtype=np.float32)
        raw = bytes(self._buffer)
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    def clear(self):
        self._buffer.clear()

    def duration(self) -> float:
        """Return duration of recorded audio in seconds."""
        return len(self._buffer) / 2 / SAMPLE_RATE  # 2 bytes per int16 sample

    def _read_chunk(self):
        if self.io_device:
            self._buffer.append(self.io_device.readAll())
            if self.on_chunk:
                self.on_chunk()

    def _on_state_changed(self, state):
        if state == QAudio.StoppedState:
            self.is_recording = False
