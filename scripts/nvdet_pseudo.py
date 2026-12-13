#!/usr/bin/env python3
"""In-domain pseudo-labels for nvdet round 2, from a detector pass over consented, non-corpus ASMR (t2a-expressive,
t2a-accents soundgasm), using what the 2026-12-12 listening check showed:
  - r1 "crying" in ASMR was moaning 10/10  -> those windows become moan=1, crying=0
  - r1 cough / sneeze / burp / shout / scream in ASMR were right only 1-2 times in 10 -> those windows become
    hard negatives for that one class (every other class masked)
Windows are 5 s around the event, cut straight from the Hub file, appended to the manifest as source "asmr_pseudo".

  python nvdet_pseudo.py --rows vm_pool/vocal_map.0of1.jsonl --manifest nvdet_manifest.jsonl --cache nvdet_cache --out nvdet_manifest_r2.jsonl
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, shutil, subprocess, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

SR = 32000
NEG = ["cough", "sneeze", "burp", "shout", "scream"]


def val(key, frac=0.15): return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache", type=Path, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-rec", type=int, default=3); ap.add_argument("--cap", type=int, default=2500); ap.add_argument("--fetchers", type=int, default=6)
    a = ap.parse_args(); random.seed(5)
    want = defaultdict(list); tally = Counter()
    rows = [json.loads(l) for l in open(a.rows)]; random.shuffle(rows)
    for d in rows:
        if d.get("error"): continue
        per = Counter()
        for e in sorted(d.get("events", []), key=lambda e: -e["peak"]):
            c = e["cls"]
            if c == "crying": lab = ("moan", {"pos": ["moan"], "known": ["moan", "crying"]})
            elif c in NEG: lab = (c, {"pos": [], "known": [c]})
            else: continue
            k, spec = lab
            if per[k] >= a.per_rec or tally[k] >= a.cap: continue
            per[k] += 1; tally[k] += 1
            mid = (e["start"] + e["end"]) / 2
            want[(d["repo"], d["path"])].append((max(0.0, mid - 2.5), k, spec, e["peak"]))
    print("windows wanted:", dict(tally), "from", len(want), "recordings", flush=True)
    from huggingface_hub import hf_hub_download
    tmp = Path(tempfile.mkdtemp(dir=str(a.cache.parent))); out_rows = []

    def job(item):
        (repo, path), wins = item; res = []
        try: f = hf_hub_download(repo, path, repo_type="dataset", local_dir=str(tmp))
        except Exception as ex: return res
        creator = path.split("/")[0]
        for st, k, spec, pk in wins:
            key = f"pseudo/{repo}/{path}@{st:.2f}/{k}"
            npy = a.cache / "asmr_pseudo" / (hashlib.md5(key.encode()).hexdigest()[:16] + ".npy")
            if not npy.exists():
                y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{st:.2f}", "-t", "5", "-i", f, "-ac", "1", "-ar", str(SR),
                                                  "-f", "s16le", "-"], capture_output=True).stdout, np.int16)
                if len(y) < SR: continue
                npy.parent.mkdir(parents=True, exist_ok=True); np.save(npy, y)
            res.append({"id": key, "npy": str(npy), "dur": 5.0, "pos": spec["pos"], "known": spec["known"], "emo": -1,
                        "split": "val" if val("asmr_pseudo" + creator) else "train", "source": "asmr_pseudo", "group": creator,
                        "r1_peak": pk, "r1_cls": "crying" if k == "moan" else k})
        Path(f).unlink(missing_ok=True); return res
    with ThreadPoolExecutor(a.fetchers) as ex:
        for i, r in enumerate(ex.map(job, list(want.items())), 1):
            out_rows += r
            if i % 200 == 0: print(f"{i}/{len(want)} recordings cut", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    with open(a.out, "w") as fo:
        for l in open(a.manifest): fo.write(l)
        for r in out_rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("added", len(out_rows), Counter((r["r1_cls"], r["split"]) for r in out_rows))


if __name__ == "__main__": main()
