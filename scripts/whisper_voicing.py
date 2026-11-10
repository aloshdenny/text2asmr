#!/usr/bin/env python3
"""How voiced a stretch of speech is: the share of its active frames that librosa.pyin finds a pitch in. A true
whisper is near 0. Calibration (2026-11-10): misslofn's "whisper" reference 0.41 and its v2-edges render 0.56, heard
by Alosh as spoken voice; soundkitten's whisper reference 0.32 (story 0.41); spoken references 0.68-0.93 (Seins
0.68, Qarnivore 0.76, Recycledrose 0.85, misslofn 0.93). A plain autocorrelation threshold (as in
generate_t2a_v1.ref_voice) read Seins' spoken voice as 0.37, so pyin it is; at 8 kHz it runs ~20x real time.

  python whisper_voicing.py a.wav b.m4a ...
"""
from __future__ import annotations
import subprocess, sys
import numpy as np

SR = 8_000
HOP = 160                                  # 20 ms


def decode(path: str, start: float | None = None, dur: float | None = None, sr: int = SR) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(start)] if start else []) + (["-t", str(dur)] if dur else []) + \
          ["-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True, timeout=1800).stdout, dtype=np.float32)


def voiced_mask(y: np.ndarray, sr: int = SR, active_db: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
    """(active, voiced) per 20 ms frame. Active = within active_db of the loud end (p99) and 10 dB over the floor."""
    import librosa
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if len(y) < 4 * 640: return np.zeros(0, bool), np.zeros(0, bool)
    rms = librosa.feature.rms(y=y, frame_length=640, hop_length=HOP)[0]
    _, voiced, _ = librosa.pyin(y, fmin=70, fmax=500, sr=SR, frame_length=640, hop_length=HOP)
    n = min(len(rms), len(voiced)); db = 20 * np.log10(rms[:n] + 1e-9)
    active = (db > np.percentile(db, 99) - active_db) & (db > np.percentile(db, 10) + 10)
    return active, voiced[:n]


def voiced_share(y: np.ndarray, sr: int = SR) -> float:
    act, v = voiced_mask(y, sr)
    return float(v[act].mean()) if act.any() else float("nan")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"{p.split('/')[-1]:40s} {voiced_share(decode(p)):.2f}", flush=True)
