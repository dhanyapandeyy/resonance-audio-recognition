"""
src/app.py
──────────
Résonance — main application window.
Supports two identification modes:
  - Fingerprint mode: Shazam-style hash matching
  - ML mode: MFCC features + Random Forest classifier
"""

import os
import numpy as np
from threading import Thread

from PyQt5.QtWidgets import (
    QMainWindow, QPushButton, QVBoxLayout, QHBoxLayout,
    QWidget, QLabel, QSizePolicy, QFileDialog, QProgressBar,
    QRadioButton
)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal, QObject
from PyQt5.QtGui import QFont

from src.audio         import AudioRecorder, SAMPLE_RATE
from src.fingerprint   import compute_fingerprints
from src.database      import query_matches, db_exists
from src.widgets       import WaveformWidget, SpectrogramWidget
from src.ml_classifier import predict as ml_predict, model_exists


# ── Signal bridge ─────────────────────────────────────────────────────────────

class Signals(QObject):
    result_ready  = pyqtSignal(list)
    status_update = pyqtSignal(str)


# ── Fingerprint identification ────────────────────────────────────────────────

def run_fingerprint(audio: np.ndarray, signals: Signals):
    signals.status_update.emit("Step 1/3: Computing fingerprints...")
    fps = compute_fingerprints(audio)

    if not fps:
        signals.result_ready.emit([])
        return

    signals.status_update.emit(f"Step 2/3: Searching {len(fps)} hashes...")
    hashes  = [h for h, t, f in fps]
    matches = query_matches(hashes)
    signals.status_update.emit("Step 3/3: Ranking results...")

    top3 = [
        (name, family, f"{count:,} matches")
        for (name, family), count in list(matches.items())[:3]
    ]
    print("\n[Fingerprint] Top matches:")
    for name, family, score in top3:
        print(f"  {name:15s} ({family})  {score}")

    signals.result_ready.emit(top3)


# ── ML identification ─────────────────────────────────────────────────────────

def run_ml(audio: np.ndarray, signals: Signals):
    signals.status_update.emit("Extracting MFCC features...")
    try:
        import librosa
        audio_resampled = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=22050)
        signals.status_update.emit("Running Random Forest classifier...")
        results = ml_predict(audio_resampled, sr=22050)
        top3 = [
            (name, "", f"{conf:.1f}% confidence")
            for name, conf in results[:3]
        ]
        print("\n[ML] Top matches:")
        for name, _, score in top3:
            print(f"  {name:15s}  {score}")
        signals.result_ready.emit(top3)
    except FileNotFoundError as e:
        signals.status_update.emit(str(e))
        signals.result_ready.emit([])
    except Exception as e:
        signals.status_update.emit(f"ML error: {e}")
        signals.result_ready.emit([])


# ── Main window ───────────────────────────────────────────────────────────────

class ResonanceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Résonance")
        self.setGeometry(300, 200, 680, 760)
        self.setStyleSheet("background-color: #1a1a1a; color: #e0e0e0;")

        self.signals = Signals()
        self.signals.result_ready.connect(self.show_results)
        self.signals.status_update.connect(self.update_status)

        self.recorder      = AudioRecorder(on_chunk=self._on_audio_chunk)
        self.last_audio_np = None
        self.current_mode  = "fingerprint"

        self._build_ui()

        self.visual_timer = QTimer()
        self.visual_timer.timeout.connect(self._refresh_visuals)
        self.visual_timer.setInterval(80)

        self.duration_timer = QTimer()
        self.duration_timer.timeout.connect(self._update_duration)
        self.duration_timer.setInterval(1000)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout  = QVBoxLayout(central)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel("Résonance")
        title.setFont(QFont("Helvetica Neue", 22, QFont.Bold))
        title.setStyleSheet("color: #ffffff; padding: 4px 0;")
        layout.addWidget(title)

        subtitle = QLabel("Instrument Recognition — Fingerprinting + ML")
        subtitle.setStyleSheet("color: #666; font-size: 12px; margin-top: -6px;")
        layout.addWidget(subtitle)

        # Mode switcher
        mode_row = QHBoxLayout()
        mode_label = QLabel("MODE:")
        mode_label.setStyleSheet("color: #555; font-size: 11px; letter-spacing: 1px;")
        mode_row.addWidget(mode_label)

        self.fp_radio = QRadioButton("Fingerprint (Shazam-style)")
        self.fp_radio.setChecked(True)
        self.fp_radio.setStyleSheet("color: #00ff78; font-size: 13px; padding: 4px 8px;")
        self.fp_radio.toggled.connect(
            lambda checked: self._set_mode("fingerprint") if checked else None
        )
        mode_row.addWidget(self.fp_radio)

        self.ml_radio = QRadioButton("ML Classifier (Random Forest)")
        self.ml_radio.setStyleSheet("color: #a78bfa; font-size: 13px; padding: 4px 8px;")
        self.ml_radio.toggled.connect(
            lambda checked: self._set_mode("ml") if checked else None
        )
        mode_row.addWidget(self.ml_radio)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # Status indicators
        ind_row = QHBoxLayout()
        db_ok = db_exists()
        self.db_label = QLabel("Fingerprint DB ready" if db_ok else "No fingerprint DB")
        self.db_label.setStyleSheet(
            f"color: {'#00ff78' if db_ok else '#ff6040'}; font-size: 11px;"
            "padding: 3px 8px; background: #111; border-radius: 4px;"
        )
        ind_row.addWidget(self.db_label)

        ml_ok = model_exists()
        self.ml_label = QLabel("ML model ready" if ml_ok else "ML model not trained yet")
        self.ml_label.setStyleSheet(
            f"color: {'#a78bfa' if ml_ok else '#888'}; font-size: 11px;"
            "padding: 3px 8px; background: #111; border-radius: 4px;"
        )
        ind_row.addWidget(self.ml_label)
        ind_row.addStretch()
        layout.addLayout(ind_row)

        # Status bar
        self.status_label = QLabel("Click Listen or Load a file to begin")
        self.status_label.setStyleSheet(
            "color: #00ff78; font-size: 13px; padding: 5px 10px;"
            "background: #0d1f15; border-radius: 4px;"
        )
        layout.addWidget(self.status_label)

        # Waveform
        wlabel = QLabel("WAVEFORM")
        wlabel.setStyleSheet("color: #444; font-size: 10px; letter-spacing: 2px;")
        layout.addWidget(wlabel)
        self.waveform = WaveformWidget()
        layout.addWidget(self.waveform)

        # Spectrogram
        slabel = QLabel("SPECTROGRAM  (low freq → bottom, time → right)")
        slabel.setStyleSheet("color: #444; font-size: 10px; letter-spacing: 1px;")
        layout.addWidget(slabel)
        self.spectrogram = SpectrogramWidget()
        layout.addWidget(self.spectrogram)

        # Row 1: Listen + Load
        row1 = QHBoxLayout()
        self.listen_button = QPushButton("Listen")
        self.listen_button.setStyleSheet("""
            QPushButton {
                background: #00c864; color: #000; font-size: 15px;
                font-weight: bold; padding: 12px 28px;
                border-radius: 8px; border: none;
            }
            QPushButton:hover { background: #00ff78; }
        """)
        self.listen_button.clicked.connect(self.toggle_listen)
        row1.addWidget(self.listen_button)

        self.load_button = QPushButton("Load Audio File")
        self.load_button.setStyleSheet("""
            QPushButton {
                background: #2a2a2a; color: #aaa; font-size: 15px;
                font-weight: bold; padding: 12px 28px;
                border-radius: 8px; border: 1px solid #444;
            }
            QPushButton:hover { background: #383838; color: #fff; }
        """)
        self.load_button.clicked.connect(self.load_audio_file)
        row1.addWidget(self.load_button)
        layout.addLayout(row1)

        # Row 2: Identify + Train ML
        row2 = QHBoxLayout()
        self.identify_button = QPushButton("Identify Instrument")
        self.identify_button.setEnabled(False)
        self.identify_button.setStyleSheet("""
            QPushButton {
                background: #2a2a2a; color: #555; font-size: 15px;
                font-weight: bold; padding: 12px 28px;
                border-radius: 8px; border: 1px solid #333;
            }
            QPushButton:enabled {
                background: #1e3a5f; color: #fff; border: 1px solid #2a6ab5;
            }
            QPushButton:enabled:hover { background: #2a5299; }
        """)
        self.identify_button.clicked.connect(self.run_identification)
        row2.addWidget(self.identify_button)

        self.train_button = QPushButton("Train ML Model")
        self.train_button.setStyleSheet("""
            QPushButton {
                background: #2a1a4a; color: #a78bfa; font-size: 13px;
                font-weight: bold; padding: 12px 20px;
                border-radius: 8px; border: 1px solid #4c3a8a;
            }
            QPushButton:hover { background: #3a2a6a; }
            QPushButton:disabled { color: #555; border-color: #333; }
        """)
        self.train_button.clicked.connect(self.run_training)
        row2.addWidget(self.train_button)
        layout.addLayout(row2)

        # Results — top 3
        results_label = QLabel("RESULTS")
        results_label.setStyleSheet(
            "color: #444; font-size: 10px; letter-spacing: 2px; margin-top: 4px;"
        )
        layout.addWidget(results_label)

        self.result_rows = []
        for i in range(3):
            row = QHBoxLayout()
            rank = QLabel(f"#{i+1}")
            rank.setFixedWidth(28)
            rank.setStyleSheet(
                f"color: {'#ffd700' if i == 0 else '#888'};"
                "font-size: 13px; font-weight: bold;"
            )
            name_label = QLabel("—")
            name_label.setStyleSheet(
                "color: #ccc; font-size: 14px; font-weight: bold; min-width: 160px;"
            )
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(12)
            bar_color = "#ffd700" if i == 0 else ("#aaa" if i == 1 else "#666")
            bar.setStyleSheet(f"""
                QProgressBar {{ background: #2a2a2a; border-radius: 6px; border: none; }}
                QProgressBar::chunk {{ background: {bar_color}; border-radius: 6px; }}
            """)
            score_label = QLabel("")
            score_label.setStyleSheet("color: #555; font-size: 11px; min-width: 120px;")
            score_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

            row.addWidget(rank)
            row.addWidget(name_label)
            row.addWidget(bar, 1)
            row.addWidget(score_label)
            self.result_rows.append((name_label, bar, score_label))
            layout.addLayout(row)

    # ── Mode ──────────────────────────────────────────────────────────────────

    def _set_mode(self, mode: str):
        self.current_mode = mode
        if mode == "fingerprint":
            self.status_label.setStyleSheet(
                "color: #00ff78; font-size: 13px; padding: 5px 10px;"
                "background: #0d1f15; border-radius: 4px;"
            )
            self.status_label.setText("Fingerprint mode — click Listen or Load")
        else:
            self.status_label.setStyleSheet(
                "color: #a78bfa; font-size: 13px; padding: 5px 10px;"
                "background: #1a1030; border-radius: 4px;"
            )
            self.status_label.setText("ML mode — click Listen or Load")

    # ── Audio ─────────────────────────────────────────────────────────────────

    def toggle_listen(self):
        if self.recorder.is_recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        self.recorder.clear()
        if not self.recorder.start():
            self.status_label.setText("Failed to start mic — check permissions")
            return
        self._clear_results()
        self.identify_button.setEnabled(False)
        self.listen_button.setText("Stop")
        self.listen_button.setStyleSheet("""
            QPushButton {
                background: #c82000; color: #fff; font-size: 15px;
                font-weight: bold; padding: 12px 28px;
                border-radius: 8px; border: none;
            }
            QPushButton:hover { background: #ff2800; }
        """)
        self.status_label.setText("Listening... play an instrument!")
        self.visual_timer.start()
        self.duration_timer.start()

    def stop_recording(self):
        self.recorder.stop()
        self.visual_timer.stop()
        self.duration_timer.stop()
        self.last_audio_np = self.recorder.get_audio()
        self.listen_button.setText("Listen")
        self.listen_button.setStyleSheet("""
            QPushButton {
                background: #00c864; color: #000; font-size: 15px;
                font-weight: bold; padding: 12px 28px;
                border-radius: 8px; border: none;
            }
            QPushButton:hover { background: #00ff78; }
        """)
        self.status_label.setText("Stopped. Press Identify to analyse.")
        self.identify_button.setEnabled(True)

    def _on_audio_chunk(self):
        pass

    def _refresh_visuals(self):
        audio = self.recorder.get_audio()
        if len(audio) > 0:
            self.waveform.update_samples(audio)
            self.spectrogram.update_fft(audio)

    def _update_duration(self):
        self.status_label.setText(
            f"Listening... {self.recorder.duration():.0f}s recorded"
        )

    # ── Load file ─────────────────────────────────────────────────────────────

    def load_audio_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File",
            os.path.expanduser("~/Downloads"),
            "Audio Files (*.mp3 *.wav *.flac *.ogg *.aiff)"
        )
        if not path:
            return
        self.status_label.setText("Loading file...")
        from PyQt5.QtWidgets import QApplication
        QApplication.processEvents()
        try:
            import librosa
            audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            self.last_audio_np = audio
            fname    = os.path.basename(path)
            duration = len(audio) / SAMPLE_RATE
            self.status_label.setText(f"Loaded: {fname}  ({duration:.1f}s)")
            self.waveform.update_samples(audio)
            self.spectrogram.load_full_audio(audio)
            self.identify_button.setEnabled(True)
            self._clear_results()
        except Exception as e:
            self.status_label.setText(f"Error loading file: {e}")

    # ── Identification ────────────────────────────────────────────────────────

    def run_identification(self):
        if self.last_audio_np is None or len(self.last_audio_np) == 0:
            self.status_label.setText("No audio yet — record or load a file first!")
            return
        self._lock_buttons()
        self._clear_results()
        audio_copy = self.last_audio_np.copy()
        target = run_ml if self.current_mode == "ml" else run_fingerprint
        Thread(target=target, args=(audio_copy, self.signals), daemon=True).start()

    # ── ML Training ───────────────────────────────────────────────────────────

    def run_training(self):
        self._lock_buttons()
        self.status_label.setText("Training ML model... (~1-2 minutes)")

        def do_train():
            from src.ml_classifier import train_classifier
            downloads = os.path.expanduser("~/Downloads")
            try:
                results = train_classifier(downloads, self.signals.status_update.emit)
                acc = results["accuracy"] * 100
                self.signals.status_update.emit(
                    f"ML model trained! Accuracy: {acc:.1f}% on held-out test set"
                )
                self.ml_label.setText("ML model ready")
                self.ml_label.setStyleSheet(
                    "color: #a78bfa; font-size: 11px;"
                    "padding: 3px 8px; background: #111; border-radius: 4px;"
                )
            except Exception as e:
                self.signals.status_update.emit(f"Training failed: {e}")
            finally:
                self.signals.result_ready.emit([])

        Thread(target=do_train, daemon=True).start()

    # ── Results ───────────────────────────────────────────────────────────────

    def _lock_buttons(self):
        self.identify_button.setEnabled(False)
        self.listen_button.setEnabled(False)
        self.load_button.setEnabled(False)
        self.train_button.setEnabled(False)

    def update_status(self, msg: str):
        self.status_label.setText(msg)

    def show_results(self, top3: list):
        self.listen_button.setEnabled(True)
        self.identify_button.setEnabled(True)
        self.load_button.setEnabled(True)
        self.train_button.setEnabled(True)

        if not top3:
            return

        self.status_label.setText(f"Best match: {top3[0][0]}")
        is_ml = self.current_mode == "ml"

        for i, (name_label, bar, score_label) in enumerate(self.result_rows):
            if i < len(top3):
                name, family, score = top3[i]
                name_label.setText(f"{name}  ({family})" if family else name)
                score_label.setText(score)
                if is_ml:
                    try:
                        pct = int(float(score.replace("% confidence", "")))
                    except Exception:
                        pct = 100 if i == 0 else 0
                else:
                    try:
                        best = int(top3[0][2].replace(",", "").replace(" matches", ""))
                        curr = int(score.replace(",", "").replace(" matches", ""))
                        pct  = int((curr / best) * 100) if best > 0 else 0
                    except Exception:
                        pct = 100 if i == 0 else 0
                bar.setValue(pct)
            else:
                name_label.setText("—")
                bar.setValue(0)
                score_label.setText("")

    def _clear_results(self):
        for name_label, bar, score_label in self.result_rows:
            name_label.setText("—")
            bar.setValue(0)
            score_label.setText("")
