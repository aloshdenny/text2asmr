#!/usr/bin/env python3
"""Build the training manifest for the nonverbal-sound detector (nvdet).

Sources (all under --nv, a local copy of aoxo/t2a-nonverbal-public) + ASMR background windows (--asmr dir of long
recordings from consented creators acquired 2026-12-11/12, never from the main corpus, so no held-out recording leaks in).

Every clip is decoded once to 32 kHz mono int16 .npy under --cache. A manifest row:
  {"id", "npy", "dur", "pos": [classes present], "known": [classes whose 0/1 is trustworthy], "emo": int|-1,
   "split": "train"|"val", "source", "group"}
Classes absent from "known" are masked out of the loss (e.g. FSD50K has no lip-smack label, so FSD clips say nothing
about lip smacks)."""
from __future__ import annotations
import argparse, hashlib, json, os, random, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

CLASSES = ["laugh", "giggle", "chuckle", "scream", "shout", "crying", "sigh", "gasp", "breath", "cough", "sneeze", "burp",
           "throat", "sniff", "lipsmack", "whisper"]
EMOS = ["Adoration", "Amusement", "Anger", "Awe", "Confusion", "Contempt", "Contentment", "Desire", "Disappointment", "Disgust",
        "Distress", "Ecstasy", "Elation", "Embarrassment", "Fear", "Guilt", "Interest", "Neutral", "Pain", "Pride", "Realization",
        "Relief", "Romantic Love", "Sadness", "Serenity", "Shame", "Surprise (Negative)", "Surprise (Positive)", "Sympathy", "Triumph"]
FSD = {"Laughter": "laugh", "Giggle": "giggle", "Chuckle_and_chortle": "chuckle", "Screaming": "scream", "Shout": "shout",
       "Yell": "shout", "Crying_and_sobbing": "crying", "Sigh": "sigh", "Gasp": "gasp", "Breathing": "breath", "Cough": "cough",
       "Sneeze": "sneeze", "Burping_and_eructation": "burp", "Whispering": "whisper"}
DS = {"laughter": "laugh", "breathing": "breath", "inhaling": "breath", "exhaling": "breath", "lipsmack": "lipsmack",
      "throat_clearing": "throat", "sigh": "sigh", "sniffing": "sniff", "cough": "cough", "coughing": "cough", "sneeze": "sneeze"}
SR = 32000
ALL = set(CLASSES)


def val(key: str, frac: float) -> bool:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def decode(src: str, dst: Path, start: float | None = None, dur: float | None = None) -> float:
    if dst.exists(): return len(np.load(dst, mmap_mode="r")) / SR
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(start)] if start is not None else []) + ["-i", src] + \
          (["-t", str(dur)] if dur else []) + ["-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    y = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.int16)
    if len(y) < SR // 4: return 0.0
    dst.parent.mkdir(parents=True, exist_ok=True); np.save(dst, y); return len(y) / SR


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nv", type=Path, required=True); ap.add_argument("--asmr", type=Path)
    ap.add_argument("--cache", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--asmr-windows", type=int, default=8); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); jobs = []                      # (src, npy, start, dur, row)

    def add(src, key, source, group, pos, known, emo=-1, start=None, dur=None, split=None):
        npy = a.cache / source / (hashlib.md5(key.encode()).hexdigest()[:16] + ".npy")
        sp = split or ("val" if val(source + group, 0.15) else "train")
        jobs.append((str(src), npy, start, dur, {"id": key, "npy": str(npy), "pos": sorted(set(pos)), "known": sorted(set(known)),
                                                  "emo": emo, "split": sp, "source": source, "group": group}))

    for sub in ("fsd50k", "fsd50k_agreement"):
        for l in open(a.nv / sub / "meta.jsonl"):
            d = json.loads(l); pos = [FSD[x] for x in d["all_labels"] if x in FSD]
            add(a.nv / sub / d["file"], f"{sub}/{d['file']}", "fsd50k", d["uploader"], pos, ALL - {"throat", "sniff", "lipsmack"})
    for l in open(a.nv / "disfluencyspeech" / "meta.jsonl"):
        d = json.loads(l); pos = [DS[x] for x in d.get("labels", []) if x in DS]
        known = ALL - ({"giggle", "chuckle"} if "laugh" in pos else set())
        add(a.nv / "disfluencyspeech" / d["file"], "ds/" + d["file"], "disfluency", d["file"], pos, known,
            split="val" if d.get("split") == "test" else "train")
    for l in open(a.nv / "coswara" / "meta.jsonl"):
        d = json.loads(l); kind = "cough" if any("cough" in x for x in d["labels"]) else "breath"
        known = ALL - ({"breath"} if kind == "cough" else {"cough"}) - {"sniff", "throat"}
        add(a.nv / "coswara" / d["file"], "cos/" + d["file"], "coswara", d["speaker"], [kind], known)
    for l in open(a.nv / "emogator" / "meta.jsonl"):
        d = json.loads(l); e = d["labels"][0]
        if e == "Amusement": pos, known = ["laugh"], {"laugh"}         # amusement bursts: laughs of every kind
        else: pos, known = [], set()                                  # other bursts: sound type unknown, emotion only
        add(a.nv / "emogator" / d["file"], "emo/" + d["file"], "emogator", d["speaker"], pos, known, emo=EMOS.index(e))
    if a.asmr:                                          # quiet ASMR talk: trustworthy zeros only for the loud/rare classes
        known = {"laugh", "giggle", "chuckle", "scream", "shout", "crying", "cough", "sneeze", "burp"}
        rng = random.Random(0)
        for f in sorted(a.asmr.rglob("*")):
            if f.suffix.lower() not in (".m4a", ".mp3", ".wav", ".ogg", ".webm", ".opus"): continue
            creator = f.parent.name
            try: total = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                                              capture_output=True, text=True).stdout.strip())
            except ValueError: continue
            if total < 60: continue
            for w in range(a.asmr_windows):
                st = rng.uniform(10, total - 10)
                add(f, f"asmr/{creator}/{f.name}@{st:.1f}", "asmr", creator, [], known, start=round(st, 2), dur=5.0)

    def run(j):
        src, npy, st, du, row = j
        if not os.path.exists(src) and src.endswith(".flac") and os.path.exists(src[:-5] + ".wav"): src = src[:-5] + ".wav"   # Coswara straight from its archives
        try: row["dur"] = round(decode(src, npy, st, du), 3)
        except Exception as e: row["dur"] = 0.0; row["err"] = str(e)[:80]
        return row
    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(run, jobs), 1):
            if r["dur"] > 0: rows.append(r)
            if i % 5000 == 0: print(f"{i}/{len(jobs)} decoded", flush=True)
    with open(a.out, "w") as fo:
        for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "clips;", Counter((r["source"], r["split"]) for r in rows))
    print("positives (train):", Counter(c for r in rows if r["split"] == "train" for c in r["pos"]))


if __name__ == "__main__": main()
