#!/usr/bin/env python3
"""Which denoiser keeps whispers? Whispered phrases (voiced fraction < 0.3 on the raw audio) from a few creators'
recordings, each run through DeepFilterNet3 (no limit / 12 / 20 / 30 dB attenuation limits) and noisereduce
(stationary, 0.8). Per variant: voice drop (p95 dB lost), VNR, and Whisper (faster-whisper medium.en) word error
rate against the corpus alignment text. Spoken phrases are scored too, as a control.

  python denoise_whisper_check.py --recs aoxo/t2a-mommy:soundkitten/<hash>.m4a ... --out D:/t2a/t2av2/dncheck.jsonl
"""
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_speech_v2 import SR16, SR48, decode48, init_deepfilter, level_stats, log
from screen_transcripts import AGES, TERMS
from voicing import measure
from text2asmr.data.segment import split_alignment

ap = argparse.ArgumentParser()
ap.add_argument("--recs", nargs="+", required=True, help="repo:path")
ap.add_argument("--per-kind", type=int, default=25)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import hf_hub_download
import torchaudio.functional as AF, noisereduce as nr
from faster_whisper import WhisperModel
asr = WhisperModel("medium.en", device="cuda", compute_type="float16")
dfm, dfs, enhance = init_deepfilter()
norm = lambda s: re.findall(r"[a-z']+", s.lower())

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(h)] / max(1, len(r))

got = {"whisper": 0, "spoken": 0}; out = open(a.out, "w")
for spec in a.recs:
    repo, f = spec.split(":", 1)
    align = json.load(open(hf_hub_download(repo, f + ".json", repo_type="dataset"), encoding="utf-8"))
    phrases = [s for s in split_alignment(align, f) if s.kind == "speech" and 3 <= s.duration <= 12 and "[" not in s.text
               and not TERMS.search(s.text.lower()) and not AGES.search(s.text.lower()) and len(norm(s.text)) >= 5]
    p = hf_hub_download(repo, f, repo_type="dataset", local_dir=str(a.out.parent / "dl")); x48 = decode48(p); os.remove(p)
    for s in phrases:
        seg = x48[int(max(0, s.start - 2.0) * SR48): int((s.end + 2.0) * SR48)]; off = min(2.0, s.start)
        r16 = AF.resample(torch.from_numpy(seg), SR48, SR16).numpy()
        clip = r16[int(off * SR16): int((off + s.duration) * SR16)]
        vf = measure(clip, SR16)["voiced_frac"]
        kind = "whisper" if vf < 0.3 else "spoken" if vf > 0.6 else None
        if kind is None or got[kind] >= a.per_kind: continue
        got[kind] += 1
        variants = {"raw": r16}
        for lim in (0, 30, 20, 12):
            y = enhance(dfm, dfs, torch.from_numpy(seg)[None], atten_lim_db=lim or None).squeeze(0).float()
            variants[f"df{lim or 'full'}"] = AF.resample(y, SR48, SR16).numpy()
        variants["nr0.8"] = nr.reduce_noise(y=r16, sr=SR16, stationary=True, prop_decrease=0.8, n_fft=512).astype(np.float32)
        rv, _ = level_stats(r16, off, off + s.duration)
        row = {"rec": f, "start": round(s.start, 2), "dur": round(s.duration, 2), "kind": kind, "voiced_raw": vf, "text": s.text.strip()}
        for k, v in variants.items():
            cv, cf = level_stats(v, off, off + s.duration)
            hyp = " ".join(x.text for x in asr.transcribe(v[int(off * SR16): int((off + s.duration) * SR16)], language="en", beam_size=5)[0])
            row[k] = {"vnr": round(cv - cf, 1), "drop": round(rv - cv, 1), "wer": round(wer(s.text, hyp), 3)}
        out.write(json.dumps(row) + "\n"); out.flush()
    log(f"{f}: whisper {got['whisper']}, spoken {got['spoken']}")
    if min(got.values()) >= a.per_kind: break
out.close()
rows = [json.loads(l) for l in open(a.out)]
for kind in ("whisper", "spoken"):
    rs = [r for r in rows if r["kind"] == kind]
    if not rs: continue
    log(f"{kind} ({len(rs)} phrases):")
    for k in ("raw", "dffull", "df30", "df20", "df12", "nr0.8"):
        log(f"  {k:7s} WER {np.mean([r[k]['wer'] for r in rs]):.3f}  VNR {np.median([r[k]['vnr'] for r in rs]):5.1f}  voice drop {np.median([r[k]['drop'] for r in rs]):4.1f} dB (p90 {np.percentile([r[k]['drop'] for r in rs], 90):.1f})")
log("CHECK_DONE")
