#!/usr/bin/env python3
"""Short non-word sounds in rendered speech: where they fall and what they sound like.

For each wav: faster-whisper word times, then every stretch outside the words (+-60 ms) where a 20 ms frame rises
within --rel dB of the voice (p95). Each burst is printed with its length, level, spectral centroid (a "psst" or
"ts" is hissy: centroid well above the voice's) and the words either side, so it can be tied to a tag, an ellipsis
or a sentence end in the script.

  python find_bursts_v2.py D:/t2a/t2av2/long_full/base/*_t0.wav
"""
import glob, sys
import numpy as np, soundfile as sf
import torch  # noqa: F401 -- loads the CUDA libraries faster-whisper needs on Windows

REL, HOP = 30.0, 0.02


def main() -> int:
    import librosa
    from faster_whisper import WhisperModel
    asr = WhisperModel("medium.en", device="cuda", compute_type="float16")
    for f in [p for arg in sys.argv[1:] for p in sorted(glob.glob(arg))]:
        y, sr = sf.read(f, dtype="float32")
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        words = [w for s in asr.transcribe(y16, language="en", beam_size=5, word_timestamps=True)[0] for w in s.words]
        h = int(sr * HOP); n = len(y) // h; fr = y[: n * h].reshape(n, h)
        db = 10 * np.log10((fr.astype(np.float64) ** 2).mean(1) + 1e-12); voice = np.percentile(db, 95)
        spec = np.abs(np.fft.rfft(fr * np.hanning(h), axis=1)); freqs = np.fft.rfftfreq(h, 1 / sr)
        cen = (spec * freqs).sum(1) / (spec.sum(1) + 1e-9)
        inword = np.zeros(n, bool)
        for w in words: inword[max(0, int((w.start - 0.06) / HOP)): int((w.end + 0.06) / HOP) + 1] = True
        loud = (db > voice - REL) & ~inword
        voice_cen = float(np.median(cen[inword & (db > voice - 15)])) if (inword & (db > voice - 15)).any() else 0.0
        print(f"== {f}  {len(y) / sr:.1f} s, voice centroid {voice_cen:.0f} Hz")
        i = 0
        while i < n:
            if not loud[i]: i += 1; continue
            j = i
            while j < n and loud[j]: j += 1
            t0, t1 = i * HOP, j * HOP
            prev = [w.word.strip() for w in words if w.end <= t0 + 0.06][-1:] or ["<start>"]
            nxt = [w.word.strip() for w in words if w.start >= t1 - 0.06][:1] or ["<end>"]
            print(f"  {t0:6.2f}s {1000 * (t1 - t0):4.0f} ms  {db[i:j].max() - voice:5.1f} dB  centroid {np.median(cen[i:j]):5.0f} Hz"
                  f"  between {prev[0]!r} and {nxt[0]!r}")
            i = j
    print("BURSTS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
