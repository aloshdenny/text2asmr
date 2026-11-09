#!/usr/bin/env python3
"""Score find_breaths_v2.py's clips with CLAP-ASMR v8.6 and a few envelope measures, written back into each folder's
breaths.json, so generate_t2a_v1.py --breaths can keep plain breaths and drop moans, sighs and rustles.

find_breaths_v2.py takes any airy, unvoiced stretch between two words. A whispered "mmm" or "ahh" is unvoiced too,
and so is a sleeve on the mic: Alosh heard soundkitten's "breathe in / let it out" breaths as moans and a raspy,
fabric-like breath at the [breathing] tag (11-09). Per clip:
  clap      v8.6 probabilities for breathing, moaning, whispering, fabric rustling, microphone touching, ...
  slope_db  loudness of the last third minus the first third: an inhale swells, an exhale (a sigh) dies away
  low_frac  share of the energy under 1 kHz: a throaty or voiced breath sits low, plain air sits high
  tone_db   a steady narrow peak over the noise: a whistle
  hiss_frac share of the energy at 2-6 kHz, where the ear is most sensitive: all of it there reads as a kettle
  hi_frac   share above 2 kHz, and vowel_db, how far the strongest 100 Hz band (0.6-5 kHz) stands over the valleys
            either side: a breath with most of its energy low and one resonance sounds like a whispered vowel, a moan
CPU only (the clips are short and few).

  python score_breaths_v2.py --pools D:/t2a/t2av2/breaths_raw/soundkitten D:/t2a/t2av2/breaths_raw/Qarnivore
"""
import argparse, json, math
from pathlib import Path
import numpy as np, soundfile as sf

LABELS = ["breathing", "kissing", "oral sounds", "moaning", "whispering", "normal speech", "tapping", "scratching",
          "crinkling", "brushing", "liquid", "spraying", "microphone touching", "sticky", "fabric rustling",
          "paper rustling", "cutting", "background music", "silence / room tone", "something else"]   # fuse_labels.LABELS
SR, MAX_S, FRAMES, N_FFT, HOP = 48000, 480000, 1001, 1024, 480                                   # train_clap_v8


def fill10(y: np.ndarray, sr: int) -> np.ndarray:
    """10 s at 48 kHz, the clip repeated to fill (how v8 saw short clips in training)."""
    from scipy.signal import resample_poly
    if sr != SR: g = math.gcd(SR, sr); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return np.pad(np.tile(y, MAX_S // y.size), (0, MAX_S % y.size)).astype(np.float32)


def envelope(y: np.ndarray, sr: int) -> dict:
    h = int(0.02 * sr); n = len(y) // h
    db = 10 * np.log10((y[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)
    k = max(1, n // 3)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2; fq = np.fft.rfftfreq(len(y), 1 / sr)
    tot = spec[fq >= 80].sum()
    out = {"slope_db": round(float(db[-k:].mean() - db[:k].mean()), 1),
           "low_frac": round(float(spec[(fq >= 80) & (fq < 1000)].sum() / tot), 3)}
    # hiss_frac: a guided inhale with 88% here was heard as "a boiling kettle"; approved ones are 0.15-0.56 (11-10)
    out["hiss_frac"] = round(float(spec[(fq >= 2000) & (fq < 6000)].sum() / tot), 3)
    out["hi_frac"] = round(float(spec[fq >= 2000].sum() / tot), 3)
    # vowel_db: soundkitten's inhale_02 (hi_frac 0.11, a 1.5-1.8 kHz peak 13.7 dB over its valleys) was heard as a
    # moan; the approved slow breaths are 6-10 dB (11-10)
    bands = 10 * np.log10(np.array([spec[(fq >= f0) & (fq < f0 + 100)].sum() for f0 in range(0, 8000, 100)]) + 1e-20)
    out["vowel_db"] = round(float(max(bands[k_] - max(bands[k_ - 6:k_ - 2].min(), bands[k_ + 3:k_ + 7].min()) for k_ in range(6, 50))), 1) if sr >= 16000 else 0.0
    # tone_db: how far the strongest 1-10 kHz bin stands over the median, in the louder half of the frames. Plain air
    # is 20-31 dB; a 0.88 s soundkitten inhale at 39 dB (a steady 3.3 kHz peak) was heard as a whistle (11-09)
    n_, h_ = 1024, 256
    if len(y) > n_ + h_:
        F = np.abs(np.fft.rfft(np.stack([y[i:i + n_] * np.hanning(n_) for i in range(0, len(y) - n_, h_)]), axis=1)) ** 2
        b = (np.fft.rfftfreq(n_, 1 / sr) >= 1000) & (np.fft.rfftfreq(n_, 1 / sr) <= 10000); F = F[:, b]
        e = F.sum(1); F = F[e >= np.percentile(e, 50)]
        out["tone_db"] = round(float(np.median(10 * np.log10(F.max(1) / (np.median(F, 1) + 1e-20) + 1e-12))), 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", type=Path, nargs="+", required=True, help="find_breaths_v2.py creator folders")
    ap.add_argument("--ckpt", type=Path, default=Path("D:/t2a/clap_v86/best"))
    a = ap.parse_args()
    import torch
    from transformers import ClapFeatureExtractor, ClapModel
    torch.set_num_threads(8)
    model = ClapModel.from_pretrained(str(a.ckpt)).eval()
    head = torch.nn.Linear(model.config.projection_dim, len(LABELS))
    head.load_state_dict(torch.load(a.ckpt / "head.pt", map_location="cpu")); head.eval()
    fe = ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")
    fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T)
    win = torch.hann_window(N_FFT, periodic=True)

    def probs(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            spec = torch.stft(torch.from_numpy(x), N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
            m = (10.0 * torch.log10(torch.clamp(torch.einsum("mf,bft->btm", fb, spec.real ** 2 + spec.imag ** 2), min=1e-10)))[:, :FRAMES, :]
            e = model.get_audio_features(input_features=m.unsqueeze(1), is_longer=torch.zeros(len(x), 1, dtype=torch.bool))
            return torch.sigmoid(head(torch.nn.functional.normalize(e, dim=-1) * 10.0)).numpy()

    for d in a.pools:
        rows = json.loads((d / "breaths.json").read_text())
        clips = [sf.read(d / r["file"], dtype="float32") for r in rows]
        P = np.concatenate([probs(np.stack([fill10(y, s) for y, s in clips[i:i + 8]])) for i in range(0, len(clips), 8)])
        for r, (y, s), p in zip(rows, clips, P):
            r["clap"] = {c: round(float(v), 3) for c, v in zip(LABELS, p) if v >= 0.02}
            r.update(envelope(y, s))
        (d / "breaths.json").write_text(json.dumps(rows, indent=1))
        print(d.name)
        for r in rows:
            c = r["clap"]
            print(f"  {r['file']:14s} {r['dur']:4.2f}s slope {r['slope_db']:+5.1f} low {r['low_frac']:.2f} | breath {c.get('breathing', 0):.2f} "
                  f"moan {c.get('moaning', 0):.2f} whisp {c.get('whispering', 0):.2f} fabric {c.get('fabric rustling', 0):.2f} "
                  f"mic {c.get('microphone touching', 0):.2f} oral {c.get('oral sounds', 0):.2f} room {c.get('silence / room tone', 0):.2f}")
    print("SCORED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
