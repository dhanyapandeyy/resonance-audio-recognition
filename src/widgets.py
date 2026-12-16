"""
src/widgets.py
──────────────
Custom PyQt5 widgets for Résonance.
- WaveformWidget: draws live PCM audio as a green oscilloscope line
- SpectrogramWidget: scrolling frequency heatmap (blue → yellow → red)
"""

import numpy as np
from PyQt5.QtWidgets import QWidget, QSizePolicy
from PyQt5.QtGui import QPainter, QColor, QPen
from PyQt5.QtCore import Qt


class WaveformWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.samples = np.zeros(1024)
        self.setMinimumHeight(100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet("background-color: #0d0d0d; border-radius: 8px;")

    def update_samples(self, data: np.ndarray):
        if len(data) > 1024:
            step = len(data) // 1024
            self.samples = data[::step][:1024]
        else:
            self.samples = np.pad(data, (0, max(0, 1024 - len(data))))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        mid  = h / 2

        painter.setPen(QPen(QColor(50, 50, 50), 1))
        painter.drawLine(0, int(mid), w, int(mid))

        if self.samples is None or len(self.samples) == 0:
            return

        painter.setPen(QPen(QColor(0, 255, 120), 1))
        n       = len(self.samples)
        x_scale = w / n
        amp     = mid * 0.85

        prev_x, prev_y = 0, int(mid - self.samples[0] * amp)
        for i in range(1, n):
            x = int(i * x_scale)
            y = int(mid - np.clip(self.samples[i], -1.0, 1.0) * amp)
            painter.drawLine(prev_x, prev_y, x, y)
            prev_x, prev_y = x, y


class SpectrogramWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.n_freqs = 128
        self.n_cols  = 200
        self.columns = np.zeros((self.n_freqs, self.n_cols))
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet("background-color: #0d0d0d; border-radius: 8px;")

    def update_fft(self, data: np.ndarray):
        """Called every 80ms during live recording."""
        if len(data) < 512:
            return
        chunk   = data[-2048:] if len(data) >= 2048 else data
        window  = np.hanning(len(chunk))
        fft     = np.abs(np.fft.rfft(chunk * window))
        fft     = fft[:self.n_freqs]
        fft     = np.log1p(fft)
        max_val = fft.max()
        if max_val > 0:
            fft /= max_val
        self.columns = np.roll(self.columns, -1, axis=1)
        self.columns[:, -1] = fft
        self.update()

    def load_full_audio(self, data: np.ndarray):
        """Render entire loaded file as a static spectrogram."""
        hop    = max(len(data) // self.n_cols, 512)
        n_fft  = 2048
        self.columns = np.zeros((self.n_freqs, self.n_cols))
        for col in range(self.n_cols):
            start = col * hop
            chunk = data[start:start + n_fft]
            if len(chunk) < n_fft:
                break
            fft     = np.abs(np.fft.rfft(chunk * np.hanning(n_fft)))
            fft     = fft[:self.n_freqs]
            fft     = np.log1p(fft)
            max_val = fft.max()
            if max_val > 0:
                fft /= max_val
            self.columns[:, col] = fft
        self.update()

    def _mag_to_color(self, v: float) -> QColor:
        v = float(np.clip(v, 0, 1))
        if v < 0.25:
            r, g, b = 0, 0, int(v * 4 * 180)
        elif v < 0.5:
            t = (v - 0.25) * 4
            r, g, b = 0, int(t * 220), int(180 - t * 180)
        elif v < 0.75:
            t = (v - 0.5) * 4
            r, g, b = int(t * 255), 220, 0
        else:
            t = (v - 0.75) * 4
            r, g, b = 255, int(220 - t * 120), 0
        return QColor(r, g, b)

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h    = self.width(), self.height()
        col_w   = max(1, w / self.n_cols)
        row_h   = max(1, h / self.n_freqs)
        for col in range(self.n_cols):
            for row in range(self.n_freqs):
                painter.fillRect(
                    int(col * col_w), int(h - (row + 1) * row_h),
                    int(col_w) + 1,   int(row_h) + 1,
                    self._mag_to_color(self.columns[row, col])
                )
