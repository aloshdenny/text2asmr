"""Shared voice measurements (pod side): voiced-frame fraction, pitch, spectral centroid of the speech frames."""
import numpy as np

SR16, HOP = 16000, 320                      # 20 ms frames


def measure(y: np.ndarray, sr: int) -> dict:
    """voiced_frac: share of speech frames (within 35 dB of the loudest frame) that pYIN calls voiced -- a whisper
    should be mostly unvoiced. f0_med / f0_st: median pitch (Hz) and its spread (semitones) over voiced frames.
    centroid: mean spectral centroid (Hz) of the speech frames (lower = darker, softer)."""
    import librosa
    x = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR16) if sr != SR16 else y.astype(np.float32)
    f0, vflag, _ = librosa.pyin(x, fmin=65, fmax=500, sr=SR16, frame_length=1024, hop_length=HOP)
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-9)
    n = min(len(db), len(vflag))
    speech = (db[:n] > db.max() - 35) & (db[:n] > -60)
    cen = librosa.feature.spectral_centroid(y=x, sr=SR16, n_fft=1024, hop_length=HOP)[0][:n]
    v = vflag[:n] & speech
    f = f0[:n][v]
    return {"voiced_frac": round(float(v.sum() / max(1, speech.sum())), 3),
            "f0_med": round(float(np.median(f)), 1) if len(f) else None,
            "f0_st": round(float(np.std(12 * np.log2(f / np.median(f)))), 2) if len(f) > 5 else None,
            "centroid": round(float(cen[speech].mean()), 0) if speech.any() else None,
            "speech_s": round(float(speech.sum() * HOP / SR16), 2)}
