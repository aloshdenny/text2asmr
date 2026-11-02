#!/usr/bin/env python3
"""Reference clips for the T2A v2 A/B, searched in each creator's full corpus recordings (the 2,000 h speech manifest
holds only minutes per creator, and its one DeclanChance recording is blocked by the transcript screen).

Per creator: recordings not blocked (title, transcript screen, blocked_recordings.txt) -> word alignment -> phrases of
6-12 s with no tags and no screened terms -> DeepFilterNet3 -> voicing.measure. Whispered (voiced fraction < 0.3) and
spoken (> 0.6) candidates are ranked by cleaned voice-to-noise ratio; the best of each is written as
<out>/<creator>_{normal,whisper}.wav (24 kHz), with <out>/voices.json ({male|female: {normal, whisper}}).

  python find_refs_v2.py --out D:/t2a/t2av2/refs2 --roles DeclanChance=male@aoxo/t2a-daddy,soundkitten=female@aoxo/t2a-mommy
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_speech_v2 import SR16, SR24, SR48, decode48, init_deepfilter, level_stats, log
from content_filter import blocked_title
from screen_transcripts import AGES, TERMS
from voicing import measure
from text2asmr.data.segment import split_alignment

def pause_after(x16: np.ndarray, t0: float, t1: float, need: float = 0.35, keep: float = 0.3) -> float | None:
    """End time for a reference clip: `keep` s into the first pause of at least `need` s in [t0, t1]. T3 is prompted
    with the clip's last speech tokens and S3Gen with its last frames, so a clip cut mid-word ("literatu-") makes
    every render open with that syllable's tail. Quiet = 22 dB under the clip's voice, or within 8 dB of its floor
    (a whisper's voice sits close to the room)."""
    h = int(0.02 * SR16); n = len(x16) // h
    db = 10 * np.log10((x16[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)
    quiet = db < max(np.percentile(db, 95) - 22, np.percentile(db, 10) + 8)
    i, b = max(0, int(t0 / 0.02)), min(n, int(t1 / 0.02))
    while i < b:
        if quiet[i]:
            j = i
            while j < n and quiet[j]: j += 1
            if (j - i) * 0.02 >= need: return i * 0.02 + keep
            i = j
        else: i += 1
    return None


ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--roles", required=True, help="creator=role@repo,...")
ap.add_argument("--blocked", type=Path, nargs="*", default=[Path(r"D:\t2a\fused\blocked_recordings.txt")])
ap.add_argument("--transcript-screen", type=Path, default=Path(r"D:\t2a\fused\transcript_screen_v3.jsonl"))
ap.add_argument("--max-recs", type=int, default=10)
ap.add_argument("--atten-lim", type=float, default=30.0, help="DeepFilterNet attenuation limit: unlimited, it ate whispers (WER 0.17 -> 0.51)")
a = ap.parse_args()
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi, hf_hub_download
import torchaudio.functional as AF
a.out.mkdir(parents=True, exist_ok=True)
blocked = {l.strip() for f in a.blocked if f.exists() for l in open(f, encoding="utf-8") if l.strip()}
blocked |= {r["rec"] for r in map(json.loads, open(a.transcript_screen, encoding="utf-8")) if r.get("blocked")}
dfm, dfs, enhance = init_deepfilter()
voices, report = {}, []
for spec in a.roles.split(","):
    cr, rest = spec.split("="); role, repo = rest.split("@")
    files = [f.path for f in HfApi().list_repo_tree(repo, path_in_repo=cr, repo_type="dataset") if f.path.endswith(".m4a")]
    ok = [f for f in files if f not in blocked and not blocked_title(f)]
    log(f"{cr}: {len(files)} recordings, {len(ok)} not blocked")
    cands = []
    for f in ok[: a.max_recs]:
        try: align = json.load(open(hf_hub_download(repo, f + ".json", repo_type="dataset"), encoding="utf-8"))
        except Exception as e: log(f"  no alignment for {f}: {type(e).__name__}"); continue
        phrases = [s for s in split_alignment(align, f) if s.kind == "speech" and 6 <= s.duration <= 12
                   and "[" not in s.text and not TERMS.search(s.text.lower()) and not AGES.search(s.text.lower())]
        if not phrases: continue
        p = hf_hub_download(repo, f, repo_type="dataset", local_dir=str(a.out / "dl"))
        x48 = decode48(p); os.remove(p)
        for s in phrases:
            seg = x48[int(max(0, s.start - 2.5) * SR48): int((s.end + 2.5) * SR48)]
            y = enhance(dfm, dfs, torch.from_numpy(seg)[None], atten_lim_db=a.atten_lim or None).squeeze(0).float()
            r16 = AF.resample(torch.from_numpy(seg), SR48, SR16).numpy(); c16 = AF.resample(y, SR48, SR16).numpy()
            c24 = AF.resample(y, SR48, SR24).numpy()
            off = min(2.5, s.start); rv, rf = level_stats(r16, off, off + s.duration); cv, cf = level_stats(c16, off, off + s.duration)
            end = pause_after(c16, off + s.duration - 0.4, off + s.duration + 1.5)
            if end is None: continue                # no pause to end on: the model would carry on its last syllable
            clip = c24[int(off * SR24): int(end * SR24)]
            m = measure(clip, SR24)
            cands.append({"creator": cr, "rec": f, "start": round(s.start, 2), "dur": round(s.duration, 2), "text": s.text.strip(),
                          "raw_vnr": round(rv - rf, 1), "clean_vnr": round(cv - cf, 1), "voice_drop": round(rv - cv, 1), **m, "_clip": clip})
        log(f"  {f}: {len(phrases)} phrases; usable whisper-like so far {sum(c['voiced_frac'] < 0.3 and c['voice_drop'] <= 6 for c in cands)}, spoken {sum(c['voiced_frac'] > 0.6 for c in cands)}")
        usable = [c for c in cands if c["voice_drop"] <= 6]      # a whisper the enhancer ate is no reference
        if sum(c["voiced_frac"] < 0.3 for c in usable) >= 3 and sum(c["voiced_frac"] > 0.6 for c in usable) >= 3: break
    cands.sort(key=lambda c: -c["clean_vnr"])
    voices[role] = {}
    for kind, test in (("normal", lambda c: c["voiced_frac"] > 0.6), ("whisper", lambda c: c["voiced_frac"] < 0.3)):
        pool = [c for c in cands if test(c) and c["voice_drop"] <= 6]
        for c in pool[:4]: log(f"  {kind}: {c['rec'][-20:]}@{c['start']} {c['dur']}s vnr {c['raw_vnr']}->{c['clean_vnr']} voiced {c['voiced_frac']} | {c['text'][:70]}")
        if not pool and kind == "whisper":       # no true whisper: the least-voiced clean phrase, flagged
            pool = sorted([c for c in cands if c["voice_drop"] <= 6 and c["clean_vnr"] >= 35], key=lambda c: c["voiced_frac"])[:1]
            if pool: log(f"  NO whispered phrase for {cr}: using the least-voiced one ({pool[0]['voiced_frac']})"); pool[0]["closest_only"] = True
        if not pool: log(f"  NO {kind} reference for {cr}"); continue
        c = pool[0]; dst = a.out / f"{cr}_{kind}.wav"; sf.write(dst, c["_clip"], SR24)
        voices[role][kind] = str(dst); report.append({k: v for k, v in c.items() if k != "_clip"} | {"kind": kind})
(a.out / "voices.json").write_text(json.dumps(voices, indent=1))
(a.out / "picked.json").write_text(json.dumps(report, indent=1))
log("REFS_DONE")
