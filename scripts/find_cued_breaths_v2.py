#!/usr/bin/env python3
"""Slow breaths a creator takes on their own cue ("Deep breath." / "Breathe in." ... "And now."), for the cued slots
of generate_t2a_v1.py --cue-breaths. The breaths find_breaths_v2.py takes between ordinary words are 0.4-0.8 s
catch-breaths; stretched to a slow breath they turned into quick gasps (Alosh, 11-09), and the noise stretch has
its limits. A breath the creator demonstrates is slow by nature.

Each --gap names a pause after a cue: pool@repo:recording@start@seconds[@out]. In it, stretches 6+ dB over the
floor, holes up to 0.15 s bridged, at least 0.6 s long, are breaths: the first an inhale, a second one an exhale
(people breathe in on the cue and out after it); after an "out" cue ("Breathe out.", "And exhale.") the first is the
exhale. The pool may be another creator's folder name, e.g. "women" for stand-in breaths from several. Scored like score_breaths_v2.py (CLAP v8.6, slope_db, low_frac) and
written as <out>/<creator>/{inhale,exhale}_cNN.wav with <out>/<creator>/breaths.json. Uncleaned, 24 kHz. CPU only.

  python find_cued_breaths_v2.py --out D:/t2a/t2av2/breaths_cued --gap soundkitten@aoxo/t2a-mommy:soundkitten/x.m4a@42.7@4.0
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_speech_v2 import FinalScreen, SR24, SR48, decode48, log
from score_breaths_v2 import FRAMES, HOP, LABELS, N_FFT, envelope, fill10
FR = 0.02


def events(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    h = int(FR * sr); n = len(y) // h
    db = 10 * np.log10((y[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)
    on = db > np.percentile(db, 10) + 6
    for i in range(1, n - 1):                       # bridge holes up to 0.15 s
        if not on[i]:
            j = i
            while j < n and not on[j]: j += 1
            if j < n and (j - i) * FR <= 0.15 and on[i - 1]: on[i:j] = True
    out, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]: j += 1
            if (j - i) * FR >= 0.6: out.append((i * FR, j * FR))
            i = j
        else: i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gap", nargs="+", required=True, help="pool@repo:recording@start@seconds[@out] (a pause after a breathing cue)")
    ap.add_argument("--ckpt", type=Path, default=Path("D:/t2a/clap_v86/best"))
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download
    import torchaudio.functional as AF
    from transformers import ClapFeatureExtractor, ClapModel
    torch.set_num_threads(8)
    model = ClapModel.from_pretrained(str(a.ckpt)).eval()
    head = torch.nn.Linear(model.config.projection_dim, len(LABELS))
    head.load_state_dict(torch.load(a.ckpt / "head.pt", map_location="cpu")); head.eval()
    fb = torch.from_numpy(np.asarray(ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused").mel_filters_slaney, dtype=np.float32).T)
    win = torch.hann_window(N_FFT, periodic=True)

    def probs(x: np.ndarray) -> dict:
        with torch.no_grad():
            s = torch.stft(torch.from_numpy(fill10(x, SR24))[None], N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
            m = (10 * torch.log10(torch.clamp(torch.einsum("mf,bft->btm", fb, s.real ** 2 + s.imag ** 2), min=1e-10)))[:, :FRAMES, :]
            e = model.get_audio_features(input_features=m.unsqueeze(1), is_longer=torch.zeros(1, 1, dtype=torch.bool))
            p = torch.sigmoid(head(torch.nn.functional.normalize(e, dim=-1) * 10.0)).numpy()[0]
        return {c: round(float(v), 3) for c, v in zip(LABELS, p) if v >= 0.02}

    screen = FinalScreen(); rows: dict = {}; audio: dict = {}
    for g in a.gap:
        who, rest = g.split("@", 1); repo, rest = rest.split(":", 1); parts = rest.split("@")
        rec, t0, dur = parts[0], float(parts[1]), float(parts[2]); kinds = ("exhale", "inhale") if parts[3:] == ["out"] else ("inhale", "exhale")
        if not screen(rec, ""): log(f"{rec}: blocked, skipped"); continue
        if rec not in audio:
            p = hf_hub_download(repo, rec, repo_type="dataset", local_dir=str(a.out / "dl"))
            audio[rec] = AF.resample(torch.from_numpy(decode48(p)), SR48, SR24).numpy(); os.remove(p)
        y = audio[rec][int(t0 * SR24): int((t0 + dur) * SR24)]
        ev = events(y, SR24)
        log(f"{who} {rec[-28:]} @{t0}+{dur}s: {len(ev)} breath(s) {[(round(s, 2), round(e - s, 2)) for s, e in ev]}")
        rs = rows.setdefault(who, [])
        for k, (s, e) in enumerate(ev[:2]):
            kind = kinds[k]
            clip = y[int(max(0.0, s - 0.05) * SR24): int(min(dur, e + 0.1) * SR24)]
            n = sum(r["kind"] == kind for r in rs)
            r = {"kind": kind, "rec": rec, "start": round(t0 + s, 2), "dur": round(len(clip) / SR24, 2), "cued": True,
                 "file": f"{kind}_c{n:02d}.wav", "clap": probs(clip), **envelope(clip, SR24)}
            (a.out / who).mkdir(parents=True, exist_ok=True); sf.write(a.out / who / r["file"], clip, SR24); rs.append(r)
            c = r["clap"]
            log(f"  {r['file']} {r['dur']}s slope {r['slope_db']:+.1f} low {r['low_frac']:.2f} | breath {c.get('breathing', 0):.2f} moan {c.get('moaning', 0):.2f} "
                f"tone {r['tone_db']:.0f}dB speech {c.get('normal speech', 0):.2f} whisp {c.get('whispering', 0):.2f} oral {c.get('oral sounds', 0):.2f} mic {c.get('microphone touching', 0):.2f} fabric {c.get('fabric rustling', 0):.2f}")
    for who, rs in rows.items(): (a.out / who / "breaths.json").write_text(json.dumps(rs, indent=1))
    log("CUED_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
