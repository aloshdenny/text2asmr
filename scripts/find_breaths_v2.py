#!/usr/bin/env python3
"""Real breaths from a creator's own recordings, for generate_t2a_v1.py --breaths (the model does not breathe on cue).

Per creator: recordings not blocked -> the silences the alignment marks between words -> stretches 8+ dB over the
local floor, 8+ dB under the voice, 0.35-2.5 s long, unvoiced, noisy (no clicks or lip smacks). One that ends just
before the next word is an inhale; one that starts just after the last word is an exhale. Written as
<out>/<creator>/{inhale,exhale}_NN.wav at 24 kHz, loudest and longest first, with <out>/<creator>/breaths.json.
Not cleaned by default: DeepFilterNet treats breath as noise and even at 12 dB left it metallic ("metal scraping").

  python find_breaths_v2.py --out D:/t2a/t2av2/breaths --roles DeclanChance@aoxo/t2a-daddy,soundkitten@aoxo/t2a-mommy
"""
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_speech_v2 import FinalScreen, SR16, SR24, SR48, decode48, init_deepfilter, log
from voicing import measure
HOP = 0.02


def frames_db(x: np.ndarray, sr: int) -> np.ndarray:
    h = int(sr * HOP); n = len(x) // h
    return 10 * np.log10((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)


def breaths_in(x16: np.ndarray, entries: list[dict], over: float = 8.0, bridge: float = 0.06) -> list[dict]:
    """Candidates in the silences between consecutive words: `over` dB above the floor, holes up to `bridge` s
    bridged (a slow breath dips between its pulls; 6 dB / 0.15 s keeps it whole)."""
    words = sorted((e for e in entries if e.get("type") == "word"), key=lambda e: float(e["start"]))
    db = frames_db(x16, SR16); voice = float(np.percentile(db[db > np.percentile(db, 50)], 90)) if len(db) else 0.0
    out = []
    for w0, w1 in zip(words, words[1:]):
        g0, g1 = float(w0["end"]), float(w1["start"])
        if not 0.5 <= g1 - g0 <= 8.0: continue
        a, b = int(g0 / HOP), min(len(db), int(g1 / HOP))
        if b <= a: continue
        floor = float(np.percentile(db[max(0, a - 250): b + 250], 10))
        on = (db[a:b] > floor + over) & (db[a:b] < voice - 8); k = max(1, int(round(bridge / HOP)))
        i = 0
        while i < len(on):
            if not on[i]: i += 1; continue
            j = i
            while j < len(on) and (on[j] or (j + k < len(on) and on[j:j + k].any())): j += 1
            t0, t1 = g0 + i * HOP, g0 + j * HOP
            i = j
            if not 0.35 <= t1 - t0 <= 2.5: continue
            before, after = t0 - g0, g1 - t1
            kind = "inhale" if after < 0.5 and after < before else "exhale" if before < 0.5 and before < after else None
            if kind is None: continue
            seg = x16[int(t0 * SR16): int(t1 * SR16)]
            crest = 20 * np.log10(np.abs(seg).max() / (np.sqrt(np.mean(seg ** 2)) + 1e-9) + 1e-9)
            if crest > 14: continue                     # a click or a lip smack
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-9; fq = np.fft.rfftfreq(len(seg), 1 / SR16)
            centroid = float((spec * fq).sum() / spec.sum()); flat = float(np.exp(np.log(spec).mean()) / spec.mean())
            if centroid < 1000: continue                # a hum or a murmur, not air
            out.append({"kind": kind, "start": round(t0, 2), "end": round(t1, 2), "dur": round(t1 - t0, 2),
                        "level_db": round(float(db[int(t0 / HOP): int(t1 / HOP)].max() - voice), 1),
                        "over_floor_db": round(float(db[int(t0 / HOP): int(t1 / HOP)].max() - floor), 1),
                        "centroid": round(centroid), "flatness": round(flat, 3), "crest_db": round(float(crest), 1)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--roles", required=True, help="creator@repo,...")
    ap.add_argument("--max-recs", type=int, default=12)
    ap.add_argument("--keep", type=int, default=30, help="clips of each kind per creator")
    ap.add_argument("--over-floor", type=float, default=8.0, help="dB above the local floor that counts as breath")
    ap.add_argument("--bridge", type=float, default=0.06, help="bridge quieter holes up to this long (s)")
    ap.add_argument("--min-dur", type=float, default=0.0, help="keep only clips at least this long (s)")
    ap.add_argument("--atten-lim", type=float, default=0.0, help="DeepFilterNet limit in dB (0 = leave the breath uncleaned)")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, hf_hub_download
    import torchaudio.functional as AF
    screen = FinalScreen(); dfm, dfs, enhance = init_deepfilter() if a.atten_lim else (None, None, None)
    for spec in a.roles.split(","):
        cr, repo = spec.split("@"); cands = []
        files = [f.path for f in HfApi().list_repo_tree(repo, path_in_repo=cr, repo_type="dataset") if f.path.endswith(".m4a")]
        ok = [f for f in files if screen(f, "")]
        log(f"{cr}: {len(files)} recordings, {len(ok)} not blocked")
        dst = a.out / cr; dst.mkdir(parents=True, exist_ok=True)
        for f in ok[: a.max_recs]:
            try: entries = json.load(open(hf_hub_download(repo, f + ".json", repo_type="dataset"), encoding="utf-8"))
            except Exception as e: log(f"  no alignment for {f}: {type(e).__name__}"); continue
            if isinstance(entries, dict): entries = entries.get("segments") or entries.get("words") or []
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=str(a.out / "dl"))
            x48 = decode48(p); os.remove(p)
            x16 = AF.resample(torch.from_numpy(x48), SR48, SR16).numpy()
            found = [c for c in breaths_in(x16, entries, a.over_floor, a.bridge) if c["dur"] >= a.min_dur]
            for c in found:
                seg = x48[int(max(0, c["start"] - 1.0) * SR48): int((c["end"] + 1.0) * SR48)]
                y = enhance(dfm, dfs, torch.from_numpy(seg)[None], atten_lim_db=a.atten_lim).squeeze(0).float() if a.atten_lim else torch.from_numpy(seg)
                off = min(1.0, c["start"]); y24 = AF.resample(y, SR48, SR24).numpy()
                clip = y24[int(off * SR24): int((off + c["dur"]) * SR24)]
                if measure(clip, SR24)["voiced_frac"] > 0.15: continue
                cands.append({**c, "rec": f, "_clip": clip})
            log(f"  {f[-24:]}: {len(found)} candidates; kept so far inhale {sum(c['kind'] == 'inhale' for c in cands)}, exhale {sum(c['kind'] == 'exhale' for c in cands)}")
            if min(sum(c["kind"] == k for c in cands) for k in ("inhale", "exhale")) >= 3 * a.keep: break
        report = []
        for kind in ("inhale", "exhale"):
            pool = sorted((c for c in cands if c["kind"] == kind), key=lambda c: -c["dur"])[: a.keep]
            for i, c in enumerate(pool):
                sf.write(dst / f"{kind}_{i:02d}.wav", c["_clip"], SR24); report.append({k: v for k, v in c.items() if k != "_clip"} | {"file": f"{kind}_{i:02d}.wav"})
            log(f"  {cr} {kind}: {len(pool)} kept; " + ", ".join(f"{c['dur']}s/{c['level_db']}dB/{c['centroid']}Hz" for c in pool[:5]))
        (dst / "breaths.json").write_text(json.dumps(report, indent=1))
    log("BREATHS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
