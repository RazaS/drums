#!/usr/bin/env python3
"""
Drum Trainer X (drums_6.py)

A full rewrite of the original drum trainer with:
- PyQt5 UI + custom canvas rendering
- Collapsible left toolbar with click-activated controls
- Clickable navigation guide dock
- Dark / Light mode toggle
- Multiple practice modes
- Improved onset detection (bandpass + spectral flux + adaptive robust threshold)
- Session CSV logging and stronger error handling

Keyboard controls (kept close to previous app):
- SPACE: start/pause
- ESC/Q: quit
- T: focus BPM
- M: edit time signature
- S: focus sticking
- P or 1..4: pattern controls
- [ / ]: lead time
- H / J: note height
- - / =: metronome pixel tolerance (-/+ 1; Shift +/-5)
- ; / ': output click advance (-/+ 1 ms; Shift +/-5)
- , / .: AV offset (-/+ 1 ms; Shift +/-5)
- C: auto-calibrate AV offset
- Z / X: sensitivity k (-/+ 0.1)
- R: recalibrate detector baseline
- D: cycle input device
- A: toggle accented downbeat
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import math
import os
import queue
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

try:
    import pygame

    HAVE_PYGAME = True
except Exception:
    pygame = None
    HAVE_PYGAME = False

# -----------------------
# Logging
# -----------------------
LOG_PATH = os.path.abspath("drum_trainer_ui.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)


# -----------------------
# Constants
# -----------------------
SAMPLE_RATE = 44100
FRAME_SIZE = 512
HOP_SIZE = FRAME_SIZE
BASELINE_SEC = 1.75
REFRACTORY_S = 0.085
RMS_EWMA_A = 0.30

FILTER_LOW_HZ = 55.0
FILTER_HIGH_HZ = 7000.0

SENS_K_DEF = 2.2
SENS_K_MIN = 0.6
SENS_K_MAX = 5.0

INITIAL_BPM = 100
INITIAL_TS = (4, 4)

NOTE_LEAD_TIME_SEC = 2.5
DEFAULT_NOTE_HEIGHT = 24
OUTPUT_CLICK_ADVANCE_MS = 40
AUDIO_VISUAL_OFFSET_MS = 0

HIT_MS_PERFECT_BASE = 30
HIT_MS_GREAT_BASE = 60
HIT_MS_GOOD_BASE = 90

PATTERNS: List[Tuple[str, int, Sequence[int]]] = [
    ("Singles", 1, (0,)),
    ("Doubles", 2, (0, 1)),
    ("Triples", 3, (0, 1, 2)),
    ("Sixteenths", 4, (0, 1, 2, 3)),
]

LANE_ORDER = ("O", "L", "K", "R", "P")


@dataclass(frozen=True)
class ModePreset:
    name: str
    lanes: frozenset
    window_scale: float = 1.0
    score_scale: float = 1.0


MODE_PRESETS: Dict[str, ModePreset] = {
    "Full Kit": ModePreset("Full Kit", frozenset({"L", "R", "O", "P", "K"}), 1.0, 1.0),
    "Hands Only": ModePreset("Hands Only", frozenset({"L", "R"}), 1.0, 1.0),
    "Feet Only": ModePreset("Feet Only", frozenset({"O", "P"}), 1.0, 1.0),
    "Center Focus": ModePreset("Center Focus", frozenset({"K"}), 1.0, 1.05),
    "Precision": ModePreset("Precision", frozenset({"L", "R", "O", "P", "K"}), 0.82, 1.15),
    "Relaxed": ModePreset("Relaxed", frozenset({"L", "R", "O", "P", "K"}), 1.28, 0.95),
}


# -----------------------
# Utilities
# -----------------------
def now_perf() -> float:
    return time.perf_counter()


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def robust_median(a: Sequence[float]) -> float:
    arr = np.asarray(a, dtype=np.float32)
    return float(np.median(arr)) if arr.size else 0.0


def robust_mad(a: Sequence[float]) -> float:
    arr = np.asarray(a, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    med = np.median(arr)
    return float(np.median(np.abs(arr - med))) + 1e-12


def make_click(freq=1000.0, ms=45, volume=0.6) -> np.ndarray:
    n = int(SAMPLE_RATE * ms / 1000.0)
    t = np.arange(n) / SAMPLE_RATE
    env = np.minimum(1.0, np.arange(n) / max(1.0, 0.002 * SAMPLE_RATE))
    env *= np.exp(-np.linspace(0, 6, n))
    sig = np.sin(2 * np.pi * freq * t) * env * volume
    sig_st = np.stack([sig, sig], axis=1)
    return np.clip(sig_st * 32767, -32768, 32767).astype(np.int16)


def parse_timesig(text: str) -> Optional[Tuple[int, int]]:
    if not text:
        return None
    buf = text.strip().replace("/", ":")
    parts = buf.split(":", 1)
    if len(parts) != 2:
        return None
    if not parts[0].isdigit() or not parts[1].isdigit():
        return None
    n = int(parts[0])
    d = int(parts[1])
    if n < 1 or n > 32:
        return None
    if d not in {1, 2, 4, 8, 16, 32, 64}:
        return None
    return n, d


def parse_sticking(s: str) -> List[List[Tuple[str, bool]]]:
    """
    Returns a list of slots, each slot is a list of (token, accent).
    Supported:
      - R, L, O, P, K
      - apostrophe accents: R'
      - rest: 0
      - chords: [LR], [L'R], [LR]'
    """
    tokens = {"R", "L", "O", "P", "K"}
    slots: List[List[Tuple[str, bool]]] = []
    i = 0
    text = s or ""
    n = len(text)

    def append_single(tok: str, acc: bool):
        if tok == "0":
            slots.append([])
        elif tok in tokens:
            slots.append([(tok, acc)])

    while i < n:
        ch = text[i]
        up = ch.upper()

        if ch in " \t\r\n,":
            i += 1
            continue

        if ch == "[":
            i += 1
            chord: List[List[object]] = []
            last_idx = None
            while i < n and text[i] != "]":
                ch2 = text[i]
                up2 = ch2.upper()
                if up2 in tokens:
                    chord.append([up2, False])
                    last_idx = len(chord) - 1
                elif ch2 == "'":
                    if last_idx is not None:
                        chord[last_idx][1] = True
                elif ch2 == "0":
                    last_idx = None
                i += 1

            if i < n and text[i] == "]":
                if (i + 1) < n and text[i + 1] == "'":
                    chord = [[tok, True] for tok, _acc in chord]
                    i += 1

            chord_tuples = [(str(tok), bool(acc)) for tok, acc in chord if str(tok) in tokens]
            slots.append(chord_tuples)
            i += 1
            continue

        if up in tokens or ch == "0":
            acc = False
            if (i + 1) < n and text[i + 1] == "'":
                acc = True
                i += 1
            append_single(up if up in tokens else "0", acc)
            i += 1
            continue

        i += 1

    if not slots:
        slots = [[("L", False)], [("R", False)]]

    return slots


# -----------------------
# Session logging
# -----------------------
class SessionLogger:
    def __init__(self):
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"drum_session_{ts}.csv"
        self._lock = threading.Lock()
        self._init_file()

    def _init_file(self):
        try:
            with open(self.filename, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "timestamp",
                        "event",
                        "rms",
                        "novelty",
                        "z_novelty",
                        "dt_ms",
                        "bpm",
                        "pattern",
                        "mode",
                        "device",
                    ]
                )
        except Exception:
            logging.exception("Failed to initialize session CSV")

    def log(
        self,
        event: str,
        rms: float = 0.0,
        novelty: float = 0.0,
        z_novelty: float = 0.0,
        dt_ms: str = "",
        bpm: str = "",
        pattern: str = "",
        mode: str = "",
        device: str = "",
    ):
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        row = [
            ts,
            event,
            f"{rms:.6f}",
            f"{novelty:.6f}",
            f"{z_novelty:.3f}",
            dt_ms,
            bpm,
            pattern,
            mode,
            device,
        ]
        try:
            with self._lock:
                with open(self.filename, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
        except Exception:
            logging.exception("Failed to append to session CSV")


# -----------------------
# Audio detector
# -----------------------
class AudioDetector:
    def __init__(self, sample_rate=SAMPLE_RATE, frame_size=FRAME_SIZE, hop_size=HOP_SIZE):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.hop_size = hop_size

        self.queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=8)
        self.stream: Optional[sd.InputStream] = None

        self.device_index: Optional[int] = None
        self.device_name: str = "Unknown"

        self.last_hit_t = 0.0
        self.sens_k = SENS_K_DEF

        nyq = self.sample_rate * 0.5
        low = clamp(FILTER_LOW_HZ / nyq, 0.001, 0.98)
        high = clamp(FILTER_HIGH_HZ / nyq, low + 0.001, 0.999)
        self.sos = butter(4, [low, high], btype="bandpass", output="sos")
        self.sos_zi = sosfilt_zi(self.sos) * 0.0

        self.prev_mag: Optional[np.ndarray] = None
        self.prev_rms = 0.0
        self.rms_ewma = 0.0

        hist_len = max(12, int(BASELINE_SEC * (self.sample_rate / self.hop_size)))
        self.nov_hist: Deque[float] = deque(maxlen=hist_len)
        self.rms_hist: Deque[float] = deque(maxlen=hist_len)

        self._open_stream()

    def _open_stream(self, device: Optional[int] = None):
        self.close_stream()
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.hop_size,
            latency="low",
            device=device,
            callback=self._callback,
        )
        self.stream.start()

        dinfo = sd.query_devices(device if device is not None else sd.default.device[0])
        self.device_index = int(dinfo["index"])
        self.device_name = str(dinfo["name"])

    def close_stream(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                logging.exception("Error while closing input stream")
            finally:
                self.stream = None

    def close(self):
        self.close_stream()

    def list_input_devices(self) -> List[Tuple[int, str]]:
        out = []
        devices = sd.query_devices()
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                out.append((i, str(d.get("name", f"Input {i}"))))
        return out

    def set_device(self, idx: int):
        self._open_stream(device=idx)

    def cycle_device(self):
        inputs = [idx for idx, _ in self.list_input_devices()]
        if not inputs:
            return
        cur = self.device_index
        if cur not in inputs:
            next_idx = inputs[0]
        else:
            pos = inputs.index(cur)
            next_idx = inputs[(pos + 1) % len(inputs)]
        self._open_stream(device=next_idx)

    def recalibrate(self):
        self.nov_hist.clear()
        self.rms_hist.clear()
        self.prev_mag = None
        self.prev_rms = 0.0
        self.rms_ewma = 0.0
        self.last_hit_t = 0.0

    def set_sensitivity(self, k: float):
        self.sens_k = float(clamp(k, SENS_K_MIN, SENS_K_MAX))

    def _callback(self, indata, frames, time_info, status):
        if status:
            logging.warning("Audio input status: %s", status)
        try:
            arr = np.asarray(indata).reshape(-1).copy()
            try:
                self.queue.put_nowait(arr)
            except queue.Full:
                try:
                    _ = self.queue.get_nowait()
                except queue.Empty:
                    pass
                self.queue.put_nowait(arr)
        except Exception:
            logging.exception("Input callback error")

    def _compute_metrics(self, samples: np.ndarray) -> Dict[str, float]:
        x = samples.astype(np.float32)

        y, self.sos_zi = sosfilt(self.sos, x, zi=self.sos_zi)
        y = y.astype(np.float32)

        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        self.rms_ewma = (1.0 - RMS_EWMA_A) * self.rms_ewma + RMS_EWMA_A * rms
        rms_rise = max(0.0, rms - self.prev_rms)
        self.prev_rms = rms

        win = np.hanning(len(y))
        mag = np.abs(np.fft.rfft(y * win))
        log_mag = np.log1p(mag)
        if self.prev_mag is None:
            self.prev_mag = log_mag

        diff = log_mag - self.prev_mag
        self.prev_mag = log_mag

        flux = float(np.sum(np.maximum(0.0, diff)))
        novelty = flux + 180.0 * rms_rise

        self.nov_hist.append(novelty)
        self.rms_hist.append(rms)

        med = robust_median(self.nov_hist)
        sigma = 1.4826 * robust_mad(self.nov_hist)
        threshold = med + self.sens_k * sigma
        z_novelty = (novelty - med) / (sigma + 1e-9)

        rms_med = robust_median(self.rms_hist)
        rms_sigma = 1.4826 * robust_mad(self.rms_hist)
        rms_floor = rms_med + 0.35 * rms_sigma
        loud_enough = rms > max(8e-5, rms_floor * 0.9)

        return {
            "rms": rms,
            "flux": flux,
            "novelty": novelty,
            "z_novelty": z_novelty,
            "threshold": threshold,
            "loud_enough": 1.0 if loud_enough else 0.0,
        }

    def get_hit(self) -> Tuple[bool, Dict[str, float]]:
        metrics = {
            "rms": 0.0,
            "flux": 0.0,
            "novelty": 0.0,
            "z_novelty": 0.0,
            "threshold": 0.0,
            "now": now_perf(),
            "loud_enough": 0.0,
        }

        latest = None
        while True:
            try:
                latest = self.queue.get_nowait()
            except queue.Empty:
                break

        if latest is None:
            return False, metrics

        metrics.update(self._compute_metrics(latest))
        metrics["now"] = now_perf()

        detected = False
        if (
            metrics["novelty"] > metrics["threshold"]
            and metrics["loud_enough"] > 0.5
            and (metrics["now"] - self.last_hit_t) > REFRACTORY_S
        ):
            self.last_hit_t = metrics["now"]
            detected = True

        return detected, metrics


# -----------------------
# Click playback
# -----------------------
class ClickPlayer:
    def __init__(self):
        self.enabled = False
        self.error: Optional[str] = None
        self.snd_click = None
        self.snd_accent = None

        if not HAVE_PYGAME:
            self.error = "pygame not available"
            return

        try:
            pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=128)
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=128)

            normal = make_click(freq=1020, ms=42, volume=0.52)
            accent = make_click(freq=1660, ms=56, volume=0.72)
            self.snd_click = pygame.sndarray.make_sound(normal)
            self.snd_accent = pygame.sndarray.make_sound(accent)
            self.enabled = True
        except Exception as exc:
            self.error = str(exc)
            self.enabled = False
            logging.exception("Failed to initialize click playback")

    def play(self, accent: bool = False):
        if not self.enabled:
            return
        try:
            if accent:
                self.snd_accent.play()
            else:
                self.snd_click.play()
        except Exception:
            logging.exception("Click playback error")

    def close(self):
        if HAVE_PYGAME:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


# -----------------------
# Game model
# -----------------------
@dataclass
class Note:
    hit_time: float
    spawned_at: float
    lane: str
    y0: float = -60.0
    judged: bool = False
    hit: bool = False
    met_click: bool = False
    accent: bool = False
    downbeat: bool = False


class DrumEngine:
    def __init__(
        self,
        detector: Optional[AudioDetector],
        click_player: ClickPlayer,
        logger_obj: SessionLogger,
    ):
        self.det = detector
        self.click_player = click_player
        self.logger = logger_obj

        self.playing = False
        self.running = True

        self.theme = "dark"
        self.mode_name = "Full Kit"

        self.bpm = INITIAL_BPM
        self.pattern_idx = 0
        self.ts_num, self.ts_den = INITIAL_TS

        self.sticking_str = "LR"
        self.sticking_seq = parse_sticking(self.sticking_str)
        self.note_slot_counter = 0

        self.lead_time = NOTE_LEAD_TIME_SEC
        self.note_height = DEFAULT_NOTE_HEIGHT
        self.met_tol_extra = 0

        self.av_offset_ms = AUDIO_VISUAL_OFFSET_MS
        self.out_advance_ms = OUTPUT_CLICK_ADVANCE_MS

        self.sens_k = SENS_K_DEF
        if self.det:
            self.det.set_sensitivity(self.sens_k)

        self.accent_enabled = False

        self.travel_distance_px = 680.0
        self.win_perfect = HIT_MS_PERFECT_BASE
        self.win_great = HIT_MS_GREAT_BASE
        self.win_good = HIT_MS_GOOD_BASE
        self.met_tol_px = max(2, int(round(self.note_height * 0.5)) + self.met_tol_extra)

        self.notes: List[Note] = []
        self.last_scheduled_time = 0.0

        self.score = 0
        self.combo = 0
        self.judged = 0
        self.perfect = 0
        self.great = 0
        self.good = 0
        self.misses = 0

        self.dt_hist_ms: Deque[float] = deque(maxlen=40)

        self.last10: Deque[float] = deque(maxlen=10)
        self.acc_series: Deque[float] = deque(maxlen=1200)

        self.last10_by_lane: Dict[str, Deque[float]] = {lane: deque(maxlen=10) for lane in LANE_ORDER}
        self.acc_series_by_lane: Dict[str, Deque[float]] = {lane: deque(maxlen=1200) for lane in LANE_ORDER}

        self.perfect_by_lane = {lane: 0 for lane in LANE_ORDER}
        self.great_by_lane = {lane: 0 for lane in LANE_ORDER}
        self.good_by_lane = {lane: 0 for lane in LANE_ORDER}
        self.misses_by_lane = {lane: 0 for lane in LANE_ORDER}

        self.status_text = ""
        self.status_until = 0.0

        self.recompute_tolerances()
        self.regenerate_notes()

        self.logger.log(
            event="SESSION_START",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )

    # ---------- status helpers ----------
    def set_status(self, text: str, seconds: float = 3.0):
        self.status_text = text
        self.status_until = now_perf() + seconds

    def current_status(self) -> str:
        if now_perf() <= self.status_until:
            return self.status_text
        return ""

    # ---------- config ----------
    def active_lanes(self) -> frozenset:
        return MODE_PRESETS[self.mode_name].lanes

    def pattern_name(self) -> str:
        return PATTERNS[self.pattern_idx][0]

    def seconds_per_beat(self) -> float:
        return 60.0 / max(1, self.bpm)

    def input_device_str(self) -> str:
        if self.det is None:
            return "Audio disabled"
        return f"[{self.det.device_index}] {self.det.device_name}"

    def set_theme(self, theme: str):
        self.theme = "light" if theme == "light" else "dark"

    def set_mode(self, mode_name: str):
        if mode_name not in MODE_PRESETS:
            return
        self.mode_name = mode_name
        self.recompute_tolerances()
        self.regenerate_notes()
        self.set_status(f"Mode: {mode_name}")
        self.logger.log(
            event=f"SET_MODE {mode_name}",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )

    def set_bpm(self, bpm: int):
        self.bpm = int(clamp(int(bpm), 20, 300))
        self.regenerate_notes()

    def set_pattern(self, idx: int):
        self.pattern_idx = int(clamp(int(idx), 0, len(PATTERNS) - 1))
        self.regenerate_notes()

    def cycle_pattern(self):
        self.set_pattern((self.pattern_idx + 1) % len(PATTERNS))

    def set_time_signature(self, n: int, d: int):
        self.ts_num = int(clamp(n, 1, 32))
        self.ts_den = d
        self.regenerate_notes()

    def set_time_signature_text(self, text: str) -> bool:
        parsed = parse_timesig(text)
        if parsed is None:
            return False
        self.set_time_signature(parsed[0], parsed[1])
        self.logger.log(
            event=f"SET_TIMESIG {self.ts_num}:{self.ts_den}",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )
        return True

    def set_sticking(self, text: str):
        cleaned = (text or "").strip()
        self.sticking_seq = parse_sticking(cleaned)
        self.sticking_str = cleaned if cleaned else "LR"
        self.regenerate_notes()
        self.logger.log(
            event=f"SET_STICKING {self.sticking_str}",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )

    def set_lead_time(self, sec: float):
        self.lead_time = float(max(1.0, sec))
        self.recompute_tolerances()
        self.regenerate_notes()

    def set_note_height(self, px: int):
        self.note_height = int(max(12, px))
        self.recompute_tolerances()

    def set_met_tol_extra(self, px: int):
        self.met_tol_extra = int(px)
        self.recompute_tolerances()

    def set_out_advance(self, ms: int):
        self.out_advance_ms = int(clamp(ms, -180, 180))

    def set_av_offset(self, ms: int):
        self.av_offset_ms = int(clamp(ms, -300, 300))
        self.regenerate_notes()

    def set_sensitivity(self, k: float):
        self.sens_k = float(clamp(k, SENS_K_MIN, SENS_K_MAX))
        if self.det:
            self.det.set_sensitivity(self.sens_k)

    def set_accent_enabled(self, enabled: bool):
        self.accent_enabled = bool(enabled)

    def set_travel_distance(self, px: float):
        px = float(max(280.0, px))
        if abs(px - self.travel_distance_px) >= 1.0:
            self.travel_distance_px = px
            self.recompute_tolerances()

    def recompute_tolerances(self):
        speed_px_s = self.travel_distance_px / max(0.001, self.lead_time)
        ms_per_px = 1000.0 / max(1e-3, speed_px_s)
        half_bar_ms = (self.note_height * 0.5) * ms_per_px

        scale = MODE_PRESETS[self.mode_name].window_scale

        self.win_perfect = int(clamp(half_bar_ms * 0.40 * scale, 10, 72))
        self.win_great = int(clamp(half_bar_ms * 0.75 * scale, self.win_perfect + 5, 145))
        self.win_good = int(clamp(half_bar_ms * 1.20 * scale, self.win_great + 5, 260))

        self.met_tol_px = max(2, int(round(self.note_height * 0.5)) + int(self.met_tol_extra))

    # ---------- scheduling ----------
    def _sticking_slot(self, idx: int) -> List[Tuple[str, bool]]:
        seq = self.sticking_seq if self.sticking_seq else [[("L", False)], [("R", False)]]
        return seq[idx % len(seq)]

    def beat_slots(self, start_t: float, bars_ahead: int = 12) -> List[Tuple[float, bool]]:
        _, subdiv, mask = PATTERNS[self.pattern_idx]
        spb = self.seconds_per_beat()

        slots: List[Tuple[float, bool]] = []
        total_beats = bars_ahead * max(1, int(self.ts_num))
        t = start_t
        offs = self.av_offset_ms / 1000.0

        for beat_idx in range(total_beats):
            downbeat = (beat_idx % max(1, self.ts_num)) == 0
            for i in range(subdiv):
                if i in mask:
                    hit_t = t + i * (spb / subdiv) + offs
                    is_downbeat = downbeat and (i == 0)
                    slots.append((hit_t, is_downbeat))
            t += spb

        return slots

    def _schedule_slot(self, hit_time: float, is_downbeat: bool):
        slot = self._sticking_slot(self.note_slot_counter)
        lanes_allowed = self.active_lanes()

        for tok, acc in slot:
            if tok in lanes_allowed:
                self.notes.append(
                    Note(
                        hit_time=hit_time,
                        spawned_at=hit_time - self.lead_time,
                        lane=tok,
                        accent=bool(acc),
                        downbeat=is_downbeat,
                    )
                )

        self.note_slot_counter += 1

    def regenerate_notes(self):
        now = now_perf()
        self.notes = []
        self.note_slot_counter = 0

        slots = self.beat_slots(now + self.lead_time, bars_ahead=12)
        for hit_t, is_downbeat in slots:
            self._schedule_slot(hit_t, is_downbeat)

        self.last_scheduled_time = slots[-1][0] if slots else now

    def _extend_schedule(self, now_t: float):
        if (self.last_scheduled_time - now_t) >= (self.lead_time + 2.0):
            return

        start = self.last_scheduled_time + self.seconds_per_beat()
        more = self.beat_slots(start, bars_ahead=8)
        if not more:
            return

        for hit_t, is_downbeat in more:
            self._schedule_slot(hit_t, is_downbeat)

        self.last_scheduled_time = more[-1][0]

    # ---------- scoring ----------
    def reset_score(self):
        self.score = 0
        self.combo = 0
        self.judged = 0
        self.perfect = 0
        self.great = 0
        self.good = 0
        self.misses = 0

        self.dt_hist_ms.clear()
        self.last10.clear()
        self.acc_series.clear()

        for lane in LANE_ORDER:
            self.last10_by_lane[lane].clear()
            self.acc_series_by_lane[lane].clear()
            self.perfect_by_lane[lane] = 0
            self.great_by_lane[lane] = 0
            self.good_by_lane[lane] = 0
            self.misses_by_lane[lane] = 0

    def toggle_play(self):
        if not self.playing:
            self.reset_score()
            self.regenerate_notes()
            self.playing = True
            self.set_status("Session started", 2.0)
        else:
            self.playing = False
            self.set_status("Paused", 2.0)

    def _record_accuracy_point(self, val01: float):
        self.last10.append(1.0 if val01 else 0.0)
        avg = sum(self.last10) / len(self.last10) if self.last10 else 1.0
        self.acc_series.append(avg)

    def _record_accuracy_point_lane(self, lane: str, val01: float):
        lane = lane.upper()
        if lane not in self.last10_by_lane:
            return
        d = self.last10_by_lane[lane]
        d.append(1.0 if val01 else 0.0)
        avg = sum(d) / len(d) if d else 1.0
        self.acc_series_by_lane[lane].append(avg)

    def judge_hit(self, hit_time: float):
        best: Optional[Note] = None
        best_adt = 1e9

        for n in self.notes:
            if n.judged:
                continue
            dt = hit_time - n.hit_time
            adt = abs(dt)
            if adt < best_adt:
                best_adt = adt
                best = n

        if best is None:
            return

        dt_ms_signed = (hit_time - best.hit_time) * 1000.0
        dt_ms = abs(dt_ms_signed)

        verdict = "MISS"
        score_add = 0
        if dt_ms <= self.win_perfect:
            verdict = "PERFECT"
            score_add = 300
        elif dt_ms <= self.win_great:
            verdict = "GREAT"
            score_add = 200
        elif dt_ms <= self.win_good:
            verdict = "GOOD"
            score_add = 100

        if verdict == "MISS":
            self.logger.log(
                event="HIT_OFFTIME",
                dt_ms=f"{dt_ms_signed:.1f}",
                bpm=str(self.bpm),
                pattern=self.pattern_name(),
                mode=self.mode_name,
                device=self.input_device_str(),
            )
            return

        mode_score_scale = MODE_PRESETS[self.mode_name].score_scale

        chord_notes = [
            m
            for m in self.notes
            if (not m.judged) and math.isclose(m.hit_time, best.hit_time, abs_tol=1e-6)
        ]

        for m in chord_notes:
            m.judged = True
            m.hit = True

            self.combo += 1
            this_add = int((score_add + min(100, self.combo * 2)) * mode_score_scale)
            self.score += this_add
            self.judged += 1

            self.dt_hist_ms.append(dt_ms_signed)
            self._record_accuracy_point(1)
            self._record_accuracy_point_lane(m.lane, 1)

            lane = m.lane
            if verdict == "PERFECT":
                self.perfect += 1
                self.perfect_by_lane[lane] += 1
            elif verdict == "GREAT":
                self.great += 1
                self.great_by_lane[lane] += 1
            elif verdict == "GOOD":
                self.good += 1
                self.good_by_lane[lane] += 1

            self.logger.log(
                event=f"HIT_{verdict}",
                dt_ms=f"{dt_ms_signed:.1f}",
                bpm=str(self.bpm),
                pattern=self.pattern_name(),
                mode=self.mode_name,
                device=self.input_device_str(),
            )

    def update_misses(self, now_t: float):
        deadline = self.win_good / 1000.0
        for n in self.notes:
            if n.judged:
                continue
            if now_t > (n.hit_time + deadline):
                n.judged = True
                n.hit = False
                self.combo = 0
                self.misses += 1
                self.judged += 1

                self._record_accuracy_point(0)
                self._record_accuracy_point_lane(n.lane, 0)
                self.misses_by_lane[n.lane] += 1

                self.logger.log(
                    event="MISS",
                    bpm=str(self.bpm),
                    pattern=self.pattern_name(),
                    mode=self.mode_name,
                    device=self.input_device_str(),
                )

    def auto_calibrate_av(self):
        vals = [x for x in self.dt_hist_ms if x is not None]
        if not vals:
            self.set_status("Auto-calibrate: no hit history yet", 3.0)
            return
        avg = sum(vals) / len(vals)
        self.av_offset_ms -= int(round(avg))
        self.av_offset_ms = int(clamp(self.av_offset_ms, -300, 300))
        self.regenerate_notes()
        self.logger.log(
            event=f"AUTO_CALIBRATE av_offset_ms={self.av_offset_ms}",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )
        self.set_status(f"Auto-calibrated AV offset -> {self.av_offset_ms} ms", 3.0)

    def overall_accuracy_pct(self) -> float:
        hits = self.perfect + self.great + self.good
        return (100.0 * hits / self.judged) if self.judged else 100.0

    def lane_accuracy_pct(self, lane: str) -> float:
        lane = lane.upper()
        hits = self.perfect_by_lane[lane] + self.great_by_lane[lane] + self.good_by_lane[lane]
        judged = hits + self.misses_by_lane[lane]
        return (100.0 * hits / judged) if judged else 100.0

    def _play_due_clicks(self, now_t: float):
        if self.click_player is None:
            return

        due = now_t + 0.002
        adv = self.out_advance_ms / 1000.0

        for n in self.notes:
            if n.met_click:
                continue
            if (n.hit_time - adv) <= due:
                accent = n.accent or (self.accent_enabled and n.downbeat)
                self.click_player.play(accent=accent)
                n.met_click = True
                self.logger.log(
                    event="METRONOME",
                    bpm=str(self.bpm),
                    pattern=self.pattern_name(),
                    mode=self.mode_name,
                    device=self.input_device_str(),
                )

    def _prune_old_notes(self, now_t: float):
        cutoff = now_t - max(3.0, self.lead_time + 0.6)
        if len(self.notes) < 1800:
            self.notes = [n for n in self.notes if (not n.judged) or (n.hit_time >= cutoff)]
        else:
            self.notes = [n for n in self.notes if n.hit_time >= cutoff]

    def cycle_device(self):
        if self.det is None:
            self.set_status("Audio input unavailable", 3.0)
            return
        self.det.cycle_device()
        self.set_status(f"Input: {self.input_device_str()}", 3.0)
        self.logger.log(
            event="DEVICE_SWITCH",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )

    def set_device(self, idx: int):
        if self.det is None:
            self.set_status("Audio input unavailable", 3.0)
            return
        self.det.set_device(idx)
        self.set_status(f"Input: {self.input_device_str()}", 3.0)
        self.logger.log(
            event="DEVICE_SWITCH",
            bpm=str(self.bpm),
            pattern=self.pattern_name(),
            mode=self.mode_name,
            device=self.input_device_str(),
        )

    def recalibrate_detector(self):
        if self.det is None:
            self.set_status("Audio input unavailable", 3.0)
            return
        self.det.recalibrate()
        self.set_status("Detector recalibrated", 2.0)

    def update(self, now_t: float):
        if not self.playing:
            return

        self._play_due_clicks(now_t)

        if self.det is not None:
            try:
                hit, m = self.det.get_hit()
                if hit:
                    self.logger.log(
                        event="MIC_HIT",
                        rms=m.get("rms", 0.0),
                        novelty=m.get("novelty", 0.0),
                        z_novelty=m.get("z_novelty", 0.0),
                        bpm=str(self.bpm),
                        pattern=self.pattern_name(),
                        mode=self.mode_name,
                        device=self.input_device_str(),
                    )
                    self.judge_hit(m.get("now", now_t))
            except Exception as exc:
                logging.exception("Detector update error")
                self.set_status(f"Audio detector error: {exc}", 4.0)

        self.update_misses(now_t)
        self._extend_schedule(now_t)
        self._prune_old_notes(now_t)

    def close(self):
        if self.det is not None:
            try:
                self.det.close()
            except Exception:
                logging.exception("Error while closing detector")
        if self.click_player is not None:
            self.click_player.close()


# -----------------------
# UI: Navigation guide
# -----------------------
class NavigationGuideWidget(QWidget):
    def __init__(self, parent: Optional[QWidget], main_window: "DrumTrainerWindow"):
        super().__init__(parent)
        self.main_window = main_window

        self.topic_map = {
            "Session": """
<h3>Session</h3>
<p>Use <b>Start / Pause</b> to control training. Score/combo reset when a new session starts.</p>
<p>Modes change lane focus and timing window behavior.</p>
""",
            "Rhythm Setup": """
<h3>Rhythm Setup</h3>
<p>Set BPM, pattern, time signature, lead time, and sticking directly from the toolbar.</p>
<p>Sticking supports accents (<code>R'</code>), rests (<code>0</code>), and chords (<code>[LR]</code>).</p>
""",
            "Detection": """
<h3>Detection</h3>
<p>The detector combines bandpass audio, spectral flux, RMS rise, and adaptive robust thresholding.</p>
<p>Use sensitivity and recalibration when room noise or mic placement changes.</p>
""",
            "Alignment": """
<h3>Alignment</h3>
<p><b>AV Offset</b> shifts scheduled hit timing. <b>Output Advance</b> offsets click playback timing.</p>
<p>Use <b>Auto-Calibrate</b> after several judged hits to align timing quickly.</p>
""",
            "Keyboard": """
<h3>Keyboard Shortcuts</h3>
<p>SPACE start/pause, T BPM, M time signature, S sticking, P/1..4 patterns.</p>
<p>[ / ] lead, H/J note height, -/= met tolerance, ;/' output advance, ,/. AV, C auto-cal.</p>
<p>Z/X sensitivity, R recalibrate, D device cycle, A downbeat accent.</p>
""",
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self.topic_list = QListWidget()
        self.topic_list.addItems(list(self.topic_map.keys()))

        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(False)

        split = QHBoxLayout()
        split.addWidget(self.topic_list, 1)
        split.addWidget(self.details, 2)
        root.addLayout(split, 1)

        quick = QHBoxLayout()
        self.btn_start_pause = QPushButton("Start/Pause")
        self.btn_recal = QPushButton("Recalibrate")
        self.btn_autocal = QPushButton("Auto-Cal")
        self.btn_theme = QPushButton("Toggle Theme")
        quick.addWidget(self.btn_start_pause)
        quick.addWidget(self.btn_recal)
        quick.addWidget(self.btn_autocal)
        quick.addWidget(self.btn_theme)
        root.addLayout(quick)

        self.topic_list.currentTextChanged.connect(self._update_details)
        self.btn_start_pause.clicked.connect(self.main_window.on_start_pause)
        self.btn_recal.clicked.connect(self.main_window.on_recalibrate)
        self.btn_autocal.clicked.connect(self.main_window.on_auto_calibrate)
        self.btn_theme.clicked.connect(self.main_window.toggle_theme)

        self.topic_list.setCurrentRow(0)

    def _update_details(self, topic: str):
        self.details.setHtml(self.topic_map.get(topic, ""))


# -----------------------
# UI: Canvas
# -----------------------
class DrumCanvas(QWidget):
    travelDistanceChanged = pyqtSignal(float)

    def __init__(self, engine: DrumEngine, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.engine = engine
        self.theme = "dark"
        self.setMinimumSize(900, 620)
        self.setFocusPolicy(Qt.StrongFocus)

        self._last_travel_distance = 0.0

        self.font_hud_big = QFont("Arial", 14, QFont.Bold)
        self.font_hud = QFont("Arial", 10)
        self.font_small = QFont("Arial", 9)

    def set_theme(self, theme: str):
        self.theme = "light" if theme == "light" else "dark"
        self.update()

    def _palette(self) -> Dict[str, QColor]:
        if self.theme == "light":
            return {
                "bg_top": QColor(246, 248, 253),
                "bg_bot": QColor(221, 227, 238),
                "panel": QColor(255, 255, 255, 210),
                "panel_border": QColor(168, 176, 194, 200),
                "grid": QColor(180, 188, 205, 180),
                "lane_fill": QColor(245, 247, 252, 120),
                "lane_line": QColor(128, 139, 165, 150),
                "hit_glow": QColor(80, 129, 230, 110),
                "hit_line": QColor(56, 96, 185),
                "text": QColor(30, 35, 48),
                "text_sub": QColor(70, 80, 102),
                "status": QColor(32, 45, 72),
            }
        return {
            "bg_top": QColor(16, 20, 30),
            "bg_bot": QColor(8, 10, 18),
            "panel": QColor(22, 26, 38, 212),
            "panel_border": QColor(78, 92, 124, 180),
            "grid": QColor(65, 79, 102, 180),
            "lane_fill": QColor(28, 34, 50, 120),
            "lane_line": QColor(90, 108, 140, 130),
            "hit_glow": QColor(109, 170, 255, 110),
            "hit_line": QColor(207, 220, 248),
            "text": QColor(232, 236, 248),
            "text_sub": QColor(184, 191, 210),
            "status": QColor(255, 233, 168),
        }

    def _layout(self):
        w = self.width()
        h = self.height()

        graph_h = max(96, int(h * 0.16))
        graph_y = 12

        y0 = -60.0
        hit_y = h - 125

        center = w // 2
        offset_h = int(clamp(w * 0.16, 110, 250))
        offset_f = int(clamp(offset_h * 1.9, 170, (w // 2) - 70))

        lanes = {
            "O": center - offset_f,
            "L": center - offset_h,
            "K": center,
            "R": center + offset_h,
            "P": center + offset_f,
        }

        lane_w = int(clamp(w * 0.07, 56, 88))
        note_w = int(clamp(lane_w * 0.84, 46, 74))

        travel = hit_y - y0
        return {
            "w": w,
            "h": h,
            "graph_y": graph_y,
            "graph_h": graph_h,
            "y0": y0,
            "hit_y": hit_y,
            "lanes": lanes,
            "lane_w": lane_w,
            "note_w": note_w,
            "travel": travel,
        }

    def resizeEvent(self, event):
        super().resizeEvent(event)
        lay = self._layout()
        travel = float(lay["travel"])
        if abs(travel - self._last_travel_distance) > 0.5:
            self._last_travel_distance = travel
            self.travelDistanceChanged.emit(travel)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)

        lay = self._layout()
        colors = self._palette()

        self._draw_background(p, lay, colors)
        self._draw_accuracy_panel(p, lay, colors)
        self._draw_lanes(p, lay, colors)
        self._draw_notes(p, lay, colors)
        self._draw_hud(p, lay, colors)

    def _draw_background(self, p: QPainter, lay, c):
        grad = QLinearGradient(0, 0, 0, lay["h"])
        grad.setColorAt(0.0, c["bg_top"])
        grad.setColorAt(1.0, c["bg_bot"])
        p.fillRect(self.rect(), grad)

        # subtle diagonal texture
        p.setPen(QPen(QColor(255, 255, 255, 8 if self.theme == "dark" else 20), 1))
        step = 32
        for x in range(-lay["h"], lay["w"], step):
            p.drawLine(x, 0, x + lay["h"], lay["h"])

    def _draw_accuracy_panel(self, p: QPainter, lay, c):
        gx = 16
        gy = lay["graph_y"]
        gw = lay["w"] - 32
        gh = lay["graph_h"]

        panel = QRectF(gx, gy, gw, gh)
        p.setPen(QPen(c["panel_border"], 1.5))
        p.setBrush(c["panel"])
        p.drawRoundedRect(panel, 12, 12)

        # grid
        p.setPen(QPen(c["grid"], 1))
        for frac in (0.0, 0.5, 1.0):
            y = gy + gh - 12 - frac * (gh - 24)
            p.drawLine(gx + 10, int(y), gx + gw - 10, int(y))

        def draw_series(series: Sequence[float], color: QColor, thickness: float = 2.0):
            if len(series) < 2:
                return
            pts = list(series)
            max_plot = int(gw - 24)
            if len(pts) > max_plot:
                pts = pts[-max_plot:]
            n = len(pts)
            x0 = gx + 12
            y0 = gy + gh - 12
            h = gh - 24

            path = QPainterPath()
            for i, v in enumerate(pts):
                x = x0 + (i * (max_plot - 1) / max(1, n - 1))
                y = y0 - clamp(v, 0.0, 1.0) * h
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)

            p.setPen(QPen(color, thickness))
            p.drawPath(path)

        # line colors
        col_all = QColor(146, 231, 184) if self.theme == "dark" else QColor(53, 149, 106)
        col_l = QColor(235, 196, 77)
        col_r = QColor(132, 203, 255)
        col_o = QColor(199, 152, 236)
        col_p = QColor(249, 172, 118)
        col_k = QColor(255, 119, 159)

        draw_series(self.engine.acc_series, col_all, 2.6)
        draw_series(self.engine.acc_series_by_lane["L"], col_l)
        draw_series(self.engine.acc_series_by_lane["R"], col_r)
        draw_series(self.engine.acc_series_by_lane["O"], col_o)
        draw_series(self.engine.acc_series_by_lane["P"], col_p)
        draw_series(self.engine.acc_series_by_lane["K"], col_k)

        avg_all = self.engine.acc_series[-1] * 100.0 if self.engine.acc_series else 100.0
        avg_l = self.engine.acc_series_by_lane["L"][-1] * 100.0 if self.engine.acc_series_by_lane["L"] else 100.0
        avg_r = self.engine.acc_series_by_lane["R"][-1] * 100.0 if self.engine.acc_series_by_lane["R"] else 100.0
        avg_o = self.engine.acc_series_by_lane["O"][-1] * 100.0 if self.engine.acc_series_by_lane["O"] else 100.0
        avg_p = self.engine.acc_series_by_lane["P"][-1] * 100.0 if self.engine.acc_series_by_lane["P"] else 100.0
        avg_k = self.engine.acc_series_by_lane["K"][-1] * 100.0 if self.engine.acc_series_by_lane["K"] else 100.0

        p.setFont(self.font_small)
        p.setPen(c["text_sub"])
        stats = (
            f"Running Accuracy (last 10): All {avg_all:0.1f}% | "
            f"L {avg_l:0.1f}% | R {avg_r:0.1f}% | O {avg_o:0.1f}% | P {avg_p:0.1f}% | K {avg_k:0.1f}%"
        )
        p.drawText(QRectF(gx + 12, gy + 6, gw - 24, 18), Qt.AlignLeft | Qt.AlignVCenter, stats)

        legend = [
            (col_all, "All"),
            (col_l, "L"),
            (col_r, "R"),
            (col_o, "O"),
            (col_p, "P"),
            (col_k, "K"),
        ]
        lx = gx + 12
        ly = gy + 28
        for col, label in legend:
            p.fillRect(QRectF(lx, ly, 14, 6), col)
            p.drawText(QRectF(lx + 18, ly - 6, 30, 16), Qt.AlignLeft | Qt.AlignVCenter, label)
            lx += 58

    def _draw_lanes(self, p: QPainter, lay, c):
        lanes = lay["lanes"]
        lane_w = lay["lane_w"]
        hit_y = lay["hit_y"]

        # lane columns
        for lane in LANE_ORDER:
            cx = lanes[lane]
            rect = QRectF(cx - lane_w * 0.5, 0, lane_w, lay["h"])
            p.setPen(QPen(c["lane_line"], 1.6))
            p.setBrush(c["lane_fill"])
            p.drawRoundedRect(rect, 6, 6)

        # hit line glow + line
        x_min = lanes["O"] - lane_w * 0.5
        x_max = lanes["P"] + lane_w * 0.5

        p.setPen(QPen(c["hit_glow"], 8))
        p.drawLine(int(x_min), int(hit_y), int(x_max), int(hit_y))
        p.setPen(QPen(c["hit_line"], 2.6))
        p.drawLine(int(x_min), int(hit_y), int(x_max), int(hit_y))

        p.setFont(self.font_hud)
        p.setPen(c["text_sub"])
        for lane in LANE_ORDER:
            cx = lanes[lane]
            p.drawText(QRectF(cx - 8, hit_y + 9, 16, 18), Qt.AlignCenter, lane)

    def _draw_notes(self, p: QPainter, lay, c):
        lanes = lay["lanes"]
        note_w = lay["note_w"]
        hit_y = lay["hit_y"]
        y0 = lay["y0"]
        now_t = now_perf()

        base = {
            "L": QColor(120, 183, 255),
            "R": QColor(120, 183, 255),
            "O": QColor(196, 141, 230),
            "P": QColor(241, 168, 108),
            "K": QColor(171, 223, 115),
        }

        for n in self.engine.notes:
            t = (now_t - n.spawned_at) / max(1e-4, self.engine.lead_time)
            if t < 0.0:
                continue

            y = y0 + t * (hit_y - y0)
            if y > lay["h"] + 40:
                continue

            if n.judged and n.hit:
                fill = QColor(104, 226, 130)
            elif n.judged and not n.hit:
                fill = QColor(231, 92, 92)
            else:
                fill = base.get(n.lane, QColor(140, 180, 240))

            cx = lanes.get(n.lane, lanes["L"])
            rect = QRectF(cx - note_w * 0.5, y, note_w, self.engine.note_height)

            shadow = QRectF(rect)
            shadow.translate(1.6, 2.2)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 70 if self.theme == "dark" else 50))
            p.drawRoundedRect(shadow, 7, 7)

            p.setBrush(fill)
            if n.accent:
                p.setPen(QPen(QColor(255, 224, 140), 2))
            else:
                p.setPen(Qt.NoPen)
            p.drawRoundedRect(rect, 7, 7)

    def _draw_hud(self, p: QPainter, lay, c):
        graph_bottom = lay["graph_y"] + lay["graph_h"]

        acc_all = self.engine.overall_accuracy_pct()
        acc_l = self.engine.lane_accuracy_pct("L")
        acc_r = self.engine.lane_accuracy_pct("R")
        acc_o = self.engine.lane_accuracy_pct("O")
        acc_p = self.engine.lane_accuracy_pct("P")
        acc_k = self.engine.lane_accuracy_pct("K")

        line1 = (
            f"{self.engine.pattern_name()} @ {self.engine.bpm} BPM   |   "
            f"TS {self.engine.ts_num}:{self.engine.ts_den}   |   "
            f"Mode {self.engine.mode_name}   |   Stick: {self.engine.sticking_str}"
        )
        line2 = (
            f"Score {self.engine.score}   Combo {self.engine.combo}   "
            f"Acc All {acc_all:0.1f}%   |   L {acc_l:0.1f}%  R {acc_r:0.1f}%  O {acc_o:0.1f}%  P {acc_p:0.1f}%  K {acc_k:0.1f}%"
        )
        line3 = (
            f"Lead {self.engine.lead_time:0.1f}s   Height {self.engine.note_height}px   "
            f"Win P/G/Gd {self.engine.win_perfect}/{self.engine.win_great}/{self.engine.win_good} ms   "
            f"MetTol {self.engine.met_tol_px}px   AV {self.engine.av_offset_ms}ms   "
            f"OutAdv {self.engine.out_advance_ms}ms   SensK {self.engine.sens_k:0.2f}   Dev: {self.engine.input_device_str()}"
        )

        p.setPen(c["text"])
        p.setFont(self.font_hud_big)
        p.drawText(QRectF(16, graph_bottom + 10, lay["w"] - 32, 24), Qt.AlignLeft | Qt.AlignVCenter, line1)

        p.setPen(c["text_sub"])
        p.setFont(self.font_hud)
        p.drawText(QRectF(16, graph_bottom + 38, lay["w"] - 32, 22), Qt.AlignLeft | Qt.AlignVCenter, line2)
        p.drawText(QRectF(16, graph_bottom + 58, lay["w"] - 32, 22), Qt.AlignLeft | Qt.AlignVCenter, line3)

        help_txt = (
            "SPACE Start/Pause   T BPM   M TimeSig   S Sticking   [/] Lead   H/J Height   "
            "-/= MetTol   ;/' OutAdv   ,/. AV   C Auto-Cal   Z/X Sens   R Recal   A Downbeat   P/1..4 Pattern"
        )
        p.setFont(self.font_small)
        p.drawText(QRectF(16, lay["h"] - 30, lay["w"] - 32, 20), Qt.AlignLeft | Qt.AlignVCenter, help_txt)

        # mode / status badges
        badge_text = "PLAYING" if self.engine.playing else "PAUSED"
        badge_col = QColor(85, 205, 130) if self.engine.playing else QColor(200, 120, 110)
        badge_rect = QRectF(lay["w"] - 118, graph_bottom + 10, 98, 26)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(badge_col.red(), badge_col.green(), badge_col.blue(), 180))
        p.drawRoundedRect(badge_rect, 9, 9)
        p.setPen(QColor(255, 255, 255))
        p.setFont(self.font_hud)
        p.drawText(badge_rect, Qt.AlignCenter, badge_text)

        status = self.engine.current_status()
        if status:
            p.setPen(c["status"])
            p.setFont(self.font_hud)
            p.drawText(
                QRectF(16, graph_bottom + 82, lay["w"] - 32, 22),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"Status: {status}",
            )


# -----------------------
# Main window
# -----------------------
DARK_QSS = """
QMainWindow, QWidget { background: #111522; color: #e7ebf7; }
QGroupBox {
  border: 1px solid #3b4a67;
  border-radius: 8px;
  margin-top: 10px;
  padding-top: 8px;
  font-weight: bold;
}
QGroupBox::title { left: 10px; padding: 0 2px; }
QPushButton {
  background: #2b3650;
  border: 1px solid #4b5f86;
  border-radius: 6px;
  padding: 5px 8px;
}
QPushButton:hover { background: #334367; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QListWidget, QTextBrowser {
  background: #1a2235;
  border: 1px solid #4b5f86;
  border-radius: 5px;
  padding: 3px;
  color: #e7ebf7;
}
QDockWidget::title {
  text-align: left;
  background: #1e263a;
  padding: 4px 8px;
  border-bottom: 1px solid #3b4a67;
}
"""

LIGHT_QSS = """
QMainWindow, QWidget { background: #f4f6fb; color: #273042; }
QGroupBox {
  border: 1px solid #a7b4cc;
  border-radius: 8px;
  margin-top: 10px;
  padding-top: 8px;
  font-weight: bold;
}
QGroupBox::title { left: 10px; padding: 0 2px; }
QPushButton {
  background: #e4e9f4;
  border: 1px solid #8da0c2;
  border-radius: 6px;
  padding: 5px 8px;
}
QPushButton:hover { background: #d8e0ef; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QListWidget, QTextBrowser {
  background: #ffffff;
  border: 1px solid #99abc9;
  border-radius: 5px;
  padding: 3px;
  color: #253047;
}
QDockWidget::title {
  text-align: left;
  background: #e9eef7;
  padding: 4px 8px;
  border-bottom: 1px solid #a7b4cc;
}
"""


class DrumTrainerWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Drum Trainer X (drums_6)")
        self.resize(1380, 900)

        self.detector: Optional[AudioDetector] = None
        detector_err = None
        try:
            self.detector = AudioDetector()
        except Exception as exc:
            detector_err = str(exc)
            logging.exception("Failed to initialize input detector")

        self.click_player = ClickPlayer()
        self.logger = SessionLogger()

        self.engine = DrumEngine(self.detector, self.click_player, self.logger)
        if detector_err:
            self.engine.set_status(f"Audio input unavailable: {detector_err}", 6.0)
        if self.click_player.error:
            self.engine.set_status(f"Click output warning: {self.click_player.error}", 6.0)

        self.canvas = DrumCanvas(self.engine)
        self.canvas.travelDistanceChanged.connect(self.engine.set_travel_distance)
        self.setCentralWidget(self.canvas)

        self.controls_collapsed = False

        self._build_controls_dock()
        self._build_guide_dock()
        self._connect_controls()
        self._refresh_device_list()

        self.apply_theme("dark")

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_frame)
        self.timer.start(1000 // 60)

        self.statusBar().showMessage(f"Logs: {os.path.abspath(self.logger.filename)}")

    # ---------- Build UI ----------
    def _build_controls_dock(self):
        self.controls_dock = QDockWidget("Toolbar", self)
        self.controls_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.controls_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.controls_dock)

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        self.btn_collapse = QPushButton("Collapse ◀")
        root_layout.addWidget(self.btn_collapse)

        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        root_layout.addWidget(self.controls_scroll, 1)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(4, 4, 4, 4)
        panel_layout.setSpacing(8)

        # Session group
        grp_session = QGroupBox("Session")
        fs = QFormLayout(grp_session)
        self.btn_start = QPushButton("Start")
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(MODE_PRESETS.keys()))
        self.theme_toggle = QCheckBox("Dark mode")
        self.theme_toggle.setChecked(True)
        self.btn_toggle_guide = QPushButton("Show/Hide Guide")
        self.btn_reset_score = QPushButton("Reset Score")
        fs.addRow("Transport", self.btn_start)
        fs.addRow("Mode", self.mode_combo)
        fs.addRow("Theme", self.theme_toggle)
        fs.addRow("Guide", self.btn_toggle_guide)
        fs.addRow("Stats", self.btn_reset_score)
        panel_layout.addWidget(grp_session)

        # Rhythm group
        grp_rhythm = QGroupBox("Rhythm")
        fr = QGridLayout(grp_rhythm)
        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(20, 300)
        self.bpm_spin.setValue(self.engine.bpm)

        self.pattern_combo = QComboBox()
        self.pattern_combo.addItems([name for name, _sub, _mask in PATTERNS])

        self.btn_cycle_pattern = QPushButton("Cycle")
        self.time_sig_edit = QLineEdit(f"{self.engine.ts_num}:{self.engine.ts_den}")
        self.btn_apply_timesig = QPushButton("Apply")

        self.lead_spin = QDoubleSpinBox()
        self.lead_spin.setRange(1.0, 8.0)
        self.lead_spin.setSingleStep(0.1)
        self.lead_spin.setValue(self.engine.lead_time)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(12, 80)
        self.height_spin.setSingleStep(2)
        self.height_spin.setValue(self.engine.note_height)

        quick_row = QHBoxLayout()
        self.btn_pat1 = QPushButton("1")
        self.btn_pat2 = QPushButton("2")
        self.btn_pat3 = QPushButton("3")
        self.btn_pat4 = QPushButton("4")
        quick_row.addWidget(self.btn_pat1)
        quick_row.addWidget(self.btn_pat2)
        quick_row.addWidget(self.btn_pat3)
        quick_row.addWidget(self.btn_pat4)

        fr.addWidget(QLabel("BPM"), 0, 0)
        fr.addWidget(self.bpm_spin, 0, 1)
        fr.addWidget(QLabel("Pattern"), 1, 0)
        fr.addWidget(self.pattern_combo, 1, 1)
        fr.addWidget(self.btn_cycle_pattern, 1, 2)
        fr.addWidget(QLabel("Quick"), 2, 0)
        fr.addLayout(quick_row, 2, 1, 1, 2)
        fr.addWidget(QLabel("Time Sig"), 3, 0)
        fr.addWidget(self.time_sig_edit, 3, 1)
        fr.addWidget(self.btn_apply_timesig, 3, 2)
        fr.addWidget(QLabel("Lead (s)"), 4, 0)
        fr.addWidget(self.lead_spin, 4, 1)
        fr.addWidget(QLabel("Note Height"), 5, 0)
        fr.addWidget(self.height_spin, 5, 1)
        panel_layout.addWidget(grp_rhythm)

        # Sticking
        grp_stick = QGroupBox("Sticking")
        fst = QGridLayout(grp_stick)
        self.sticking_edit = QLineEdit(self.engine.sticking_str)
        self.btn_apply_sticking = QPushButton("Apply")
        self.chk_downbeat = QCheckBox("Downbeat accent")
        self.chk_downbeat.setChecked(self.engine.accent_enabled)
        fst.addWidget(QLabel("Pattern"), 0, 0)
        fst.addWidget(self.sticking_edit, 0, 1)
        fst.addWidget(self.btn_apply_sticking, 0, 2)
        fst.addWidget(self.chk_downbeat, 1, 0, 1, 3)
        panel_layout.addWidget(grp_stick)

        # Alignment
        grp_align = QGroupBox("Alignment")
        fa = QFormLayout(grp_align)
        self.met_tol_spin = QSpinBox()
        self.met_tol_spin.setRange(-40, 120)
        self.met_tol_spin.setValue(self.engine.met_tol_extra)

        self.out_adv_spin = QSpinBox()
        self.out_adv_spin.setRange(-180, 180)
        self.out_adv_spin.setValue(self.engine.out_advance_ms)

        self.av_offset_spin = QSpinBox()
        self.av_offset_spin.setRange(-300, 300)
        self.av_offset_spin.setValue(self.engine.av_offset_ms)

        self.btn_auto_cal = QPushButton("Auto-Calibrate")

        fa.addRow("MetTol extra px", self.met_tol_spin)
        fa.addRow("Output advance ms", self.out_adv_spin)
        fa.addRow("A/V offset ms", self.av_offset_spin)
        fa.addRow("Auto", self.btn_auto_cal)
        panel_layout.addWidget(grp_align)

        # Detection
        grp_det = QGroupBox("Detection")
        fd = QGridLayout(grp_det)
        self.sens_spin = QDoubleSpinBox()
        self.sens_spin.setDecimals(2)
        self.sens_spin.setRange(SENS_K_MIN, SENS_K_MAX)
        self.sens_spin.setSingleStep(0.1)
        self.sens_spin.setValue(self.engine.sens_k)

        self.btn_recal = QPushButton("Recalibrate")
        self.device_combo = QComboBox()
        self.btn_refresh_devices = QPushButton("Refresh")
        self.btn_cycle_device = QPushButton("Cycle")

        fd.addWidget(QLabel("Sensitivity"), 0, 0)
        fd.addWidget(self.sens_spin, 0, 1)
        fd.addWidget(self.btn_recal, 0, 2)
        fd.addWidget(QLabel("Input Device"), 1, 0)
        fd.addWidget(self.device_combo, 1, 1)
        fd.addWidget(self.btn_refresh_devices, 1, 2)
        fd.addWidget(self.btn_cycle_device, 2, 2)
        panel_layout.addWidget(grp_det)

        panel_layout.addStretch(1)

        self.controls_scroll.setWidget(panel)
        self.controls_dock.setWidget(root)

    def _build_guide_dock(self):
        self.guide_dock = QDockWidget("Navigation Guide", self)
        self.guide_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.guide_dock.setFeatures(
            QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )
        self.guide_widget = NavigationGuideWidget(self, self)
        self.guide_dock.setWidget(self.guide_widget)
        self.addDockWidget(Qt.RightDockWidgetArea, self.guide_dock)

    def _connect_controls(self):
        self.btn_collapse.clicked.connect(self.toggle_controls_collapse)

        self.btn_start.clicked.connect(self.on_start_pause)
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        self.theme_toggle.toggled.connect(self.on_theme_toggled)
        self.btn_toggle_guide.clicked.connect(self.on_toggle_guide)
        self.btn_reset_score.clicked.connect(self.on_reset_score)

        self.bpm_spin.valueChanged.connect(self.on_bpm_changed)
        self.pattern_combo.currentIndexChanged.connect(self.on_pattern_changed)
        self.btn_cycle_pattern.clicked.connect(self.on_cycle_pattern)

        self.btn_pat1.clicked.connect(lambda: self.pattern_combo.setCurrentIndex(0))
        self.btn_pat2.clicked.connect(lambda: self.pattern_combo.setCurrentIndex(1))
        self.btn_pat3.clicked.connect(lambda: self.pattern_combo.setCurrentIndex(2))
        self.btn_pat4.clicked.connect(lambda: self.pattern_combo.setCurrentIndex(3))

        self.btn_apply_timesig.clicked.connect(self.on_apply_timesig)
        self.lead_spin.valueChanged.connect(self.on_lead_changed)
        self.height_spin.valueChanged.connect(self.on_height_changed)

        self.btn_apply_sticking.clicked.connect(self.on_apply_sticking)
        self.chk_downbeat.toggled.connect(self.on_downbeat_toggle)

        self.met_tol_spin.valueChanged.connect(self.on_met_tol_changed)
        self.out_adv_spin.valueChanged.connect(self.on_out_adv_changed)
        self.av_offset_spin.valueChanged.connect(self.on_av_offset_changed)
        self.btn_auto_cal.clicked.connect(self.on_auto_calibrate)

        self.sens_spin.valueChanged.connect(self.on_sensitivity_changed)
        self.btn_recal.clicked.connect(self.on_recalibrate)
        self.btn_refresh_devices.clicked.connect(self._refresh_device_list)
        self.btn_cycle_device.clicked.connect(self.on_cycle_device)
        self.device_combo.currentIndexChanged.connect(self.on_device_selected)

    # ---------- Control handlers ----------
    def toggle_controls_collapse(self):
        self.controls_collapsed = not self.controls_collapsed
        if self.controls_collapsed:
            self.controls_scroll.setVisible(False)
            self.btn_collapse.setText("Expand ▶")
            self.controls_dock.setMinimumWidth(58)
            self.controls_dock.setMaximumWidth(78)
        else:
            self.controls_scroll.setVisible(True)
            self.btn_collapse.setText("Collapse ◀")
            self.controls_dock.setMinimumWidth(300)
            self.controls_dock.setMaximumWidth(600)

    def on_start_pause(self):
        self.engine.toggle_play()
        self.btn_start.setText("Pause" if self.engine.playing else "Start")

    def on_mode_changed(self, mode: str):
        self.engine.set_mode(mode)

    def on_theme_toggled(self, checked: bool):
        self.apply_theme("dark" if checked else "light")

    def toggle_theme(self):
        self.theme_toggle.setChecked(not self.theme_toggle.isChecked())

    def on_toggle_guide(self):
        self.guide_dock.setVisible(not self.guide_dock.isVisible())

    def on_reset_score(self):
        self.engine.reset_score()
        self.engine.set_status("Score reset", 2.0)

    def on_bpm_changed(self, bpm: int):
        self.engine.set_bpm(bpm)

    def on_pattern_changed(self, idx: int):
        self.engine.set_pattern(idx)

    def on_cycle_pattern(self):
        self.engine.cycle_pattern()
        self.pattern_combo.blockSignals(True)
        self.pattern_combo.setCurrentIndex(self.engine.pattern_idx)
        self.pattern_combo.blockSignals(False)

    def on_apply_timesig(self):
        txt = self.time_sig_edit.text().strip()
        if not self.engine.set_time_signature_text(txt):
            QMessageBox.warning(self, "Invalid Time Signature", "Use format N:D or N/D (e.g., 4:4, 7/8).")
            return
        self.time_sig_edit.setText(f"{self.engine.ts_num}:{self.engine.ts_den}")

    def on_lead_changed(self, sec: float):
        self.engine.set_lead_time(sec)

    def on_height_changed(self, px: int):
        self.engine.set_note_height(px)

    def on_apply_sticking(self):
        txt = self.sticking_edit.text()
        self.engine.set_sticking(txt)

    def on_downbeat_toggle(self, checked: bool):
        self.engine.set_accent_enabled(checked)

    def on_met_tol_changed(self, px: int):
        self.engine.set_met_tol_extra(px)

    def on_out_adv_changed(self, ms: int):
        self.engine.set_out_advance(ms)

    def on_av_offset_changed(self, ms: int):
        self.engine.set_av_offset(ms)

    def on_auto_calibrate(self):
        self.engine.auto_calibrate_av()
        self.av_offset_spin.blockSignals(True)
        self.av_offset_spin.setValue(self.engine.av_offset_ms)
        self.av_offset_spin.blockSignals(False)

    def on_sensitivity_changed(self, k: float):
        self.engine.set_sensitivity(k)

    def on_recalibrate(self):
        self.engine.recalibrate_detector()

    def on_cycle_device(self):
        try:
            self.engine.cycle_device()
            self._refresh_device_list(select_current=True)
        except Exception as exc:
            logging.exception("Failed to cycle device")
            QMessageBox.warning(self, "Device Error", f"Could not cycle input device:\n{exc}")

    def on_device_selected(self, combo_idx: int):
        if combo_idx < 0:
            return
        device_idx = self.device_combo.itemData(combo_idx)
        if device_idx is None or device_idx < 0:
            return
        try:
            self.engine.set_device(int(device_idx))
            self._refresh_device_list(select_current=True)
        except Exception as exc:
            logging.exception("Failed to set input device")
            QMessageBox.warning(self, "Device Error", f"Could not switch input device:\n{exc}")

    def _refresh_device_list(self, select_current: bool = True):
        self.device_combo.blockSignals(True)
        self.device_combo.clear()

        if self.engine.det is None:
            self.device_combo.addItem("Audio disabled", -1)
            self.device_combo.blockSignals(False)
            return

        devices = self.engine.det.list_input_devices()
        if not devices:
            self.device_combo.addItem("No input devices", -1)
            self.device_combo.blockSignals(False)
            return

        cur_idx = self.engine.det.device_index
        sel_row = 0

        for row, (idx, name) in enumerate(devices):
            self.device_combo.addItem(f"[{idx}] {name}", idx)
            if select_current and idx == cur_idx:
                sel_row = row

        self.device_combo.setCurrentIndex(sel_row)
        self.device_combo.blockSignals(False)

    # ---------- Theme ----------
    def apply_theme(self, theme: str):
        theme = "light" if theme == "light" else "dark"
        self.engine.set_theme(theme)
        self.canvas.set_theme(theme)

        if theme == "dark":
            self.setStyleSheet(DARK_QSS)
        else:
            self.setStyleSheet(LIGHT_QSS)

        self.theme_toggle.blockSignals(True)
        self.theme_toggle.setChecked(theme == "dark")
        self.theme_toggle.blockSignals(False)

    # ---------- Frame loop ----------
    def on_frame(self):
        now_t = now_perf()
        try:
            self.engine.update(now_t)
            self.canvas.update()
            self.btn_start.setText("Pause" if self.engine.playing else "Start")
        except Exception as exc:
            logging.exception("Runtime frame error")
            self.timer.stop()
            QMessageBox.critical(self, "Runtime Error", f"Frame update failed:\n{exc}")

    # ---------- Keyboard ----------
    def keyPressEvent(self, event):
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextBrowser, QListWidget)):
            if event.key() == Qt.Key_Escape:
                focus.clearFocus()
                return
            super().keyPressEvent(event)
            return

        key = event.key()
        mods = event.modifiers()
        shift = bool(mods & Qt.ShiftModifier)
        step_ms = 5 if shift else 1
        step_px = 5 if shift else 1

        handled = True

        if key == Qt.Key_Space:
            self.on_start_pause()
        elif key in (Qt.Key_Escape, Qt.Key_Q):
            self.close()
        elif key == Qt.Key_T:
            self.bpm_spin.setFocus()
            self.bpm_spin.selectAll()
        elif key == Qt.Key_M:
            cur = f"{self.engine.ts_num}:{self.engine.ts_den}"
            txt, ok = QInputDialog.getText(self, "Time Signature", "Enter N:D or N/D", text=cur)
            if ok:
                self.time_sig_edit.setText(txt)
                self.on_apply_timesig()
        elif key == Qt.Key_S:
            self.sticking_edit.setFocus()
            self.sticking_edit.selectAll()
        elif key == Qt.Key_BracketLeft:
            self.lead_spin.setValue(max(1.0, self.lead_spin.value() - 0.5))
        elif key == Qt.Key_BracketRight:
            self.lead_spin.setValue(self.lead_spin.value() + 0.5)
        elif key == Qt.Key_H:
            self.height_spin.setValue(max(12, self.height_spin.value() - 4))
        elif key == Qt.Key_J:
            self.height_spin.setValue(self.height_spin.value() + 4)
        elif key == Qt.Key_Minus:
            self.met_tol_spin.setValue(self.met_tol_spin.value() - step_px)
        elif key in (Qt.Key_Equal, Qt.Key_Plus):
            self.met_tol_spin.setValue(self.met_tol_spin.value() + step_px)
        elif key == Qt.Key_Semicolon:
            self.out_adv_spin.setValue(self.out_adv_spin.value() - step_ms)
        elif key == Qt.Key_Apostrophe:
            self.out_adv_spin.setValue(self.out_adv_spin.value() + step_ms)
        elif key == Qt.Key_Comma:
            self.av_offset_spin.setValue(self.av_offset_spin.value() - step_ms)
        elif key == Qt.Key_Period:
            self.av_offset_spin.setValue(self.av_offset_spin.value() + step_ms)
        elif key == Qt.Key_C:
            self.on_auto_calibrate()
        elif key == Qt.Key_Z:
            self.sens_spin.setValue(round(max(SENS_K_MIN, self.sens_spin.value() - 0.1), 2))
        elif key == Qt.Key_X:
            self.sens_spin.setValue(round(min(SENS_K_MAX, self.sens_spin.value() + 0.1), 2))
        elif key == Qt.Key_R:
            self.on_recalibrate()
        elif key == Qt.Key_A:
            self.chk_downbeat.setChecked(not self.chk_downbeat.isChecked())
        elif key == Qt.Key_P:
            self.on_cycle_pattern()
        elif key == Qt.Key_D:
            self.on_cycle_device()
        elif key == Qt.Key_1:
            self.pattern_combo.setCurrentIndex(0)
        elif key == Qt.Key_2:
            self.pattern_combo.setCurrentIndex(1)
        elif key == Qt.Key_3:
            self.pattern_combo.setCurrentIndex(2)
        elif key == Qt.Key_4:
            self.pattern_combo.setCurrentIndex(3)
        else:
            handled = False

        if not handled:
            super().keyPressEvent(event)

    # ---------- close ----------
    def closeEvent(self, event):
        try:
            self.timer.stop()
            self.engine.close()
        except Exception:
            logging.exception("Error during closeEvent")
        finally:
            print(f"Session log saved to: {os.path.abspath(self.logger.filename)}")
            super().closeEvent(event)


# -----------------------
# Entry points
# -----------------------
def run_headless_check() -> int:
    try:
        assert parse_timesig("4:4") == (4, 4)
        assert parse_timesig("7/8") == (7, 8)
        slots = parse_sticking("R[LR]'K0")
        assert isinstance(slots, list) and len(slots) >= 1
        click = make_click(1000.0, 40, 0.5)
        assert click.ndim == 2 and click.shape[1] == 2

        logger_obj = SessionLogger()
        logger_obj.log(event="HEADLESS_CHECK")

        print("Headless check OK")
        print(f"Logger path: {os.path.abspath(logger_obj.filename)}")
        return 0
    except Exception:
        traceback.print_exc()
        return 1


def install_exception_hook():
    def _hook(exctype, value, tb):
        logging.error("Uncaught exception", exc_info=(exctype, value, tb))
        print("".join(traceback.format_exception(exctype, value, tb)), file=sys.stderr)

    sys.excepthook = _hook


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Drum Trainer X")
    parser.add_argument("--headless-check", action="store_true", help="Run a non-GUI validation check and exit")
    args = parser.parse_args(argv)

    if args.headless_check:
        return run_headless_check()

    install_exception_hook()

    app = QApplication(sys.argv)
    win = DrumTrainerWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
