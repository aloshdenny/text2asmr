#!/usr/bin/env python3
"""Freesound pull (CC0 / CC-BY, acquire_freesound.py) -> stems for the StemMixer.

The search query is the label. Clips are dropped when they are external-check or MixBench clips (--drop-ids), when a
trained checkpoint hears voice in the first 10 s (max vocal prob > 0.25), and when the checkpoint's score for the query
label is in the bottom quarter of that label's clips (off-topic search hits). The screen sees only the first 10 s; the
whole file is the stem and the mixer finds its active spans.
  python stem_fs_stems.py <screen checkpoint dir> --pool D:/t2a/fs_new/pool.jsonl --clips D:/t2a/fs_new/clips --drop-ids D:/t2a/fs_new/drop_ids.txt"""
import argparse, json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from stem_real_stems import screen, VOICE

VOICE_MAX, LOW_Q = 0.25, 0.25


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--pool", required=True); ap.add_argument("--clips", required=True)
    ap.add_argument("--drop-ids", default=None); ap.add_argument("--out", default="D:/t2a/mixbench/stems_fs.jsonl"); a = ap.parse_args()
    drop = {int(x) for x in open(a.drop_ids).read().split()} if a.drop_ids else set()
    rows = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
    rows = [r for r in rows if r["fs_id"] not in drop and (Path(a.clips) / f"fs_{r['fs_id']}.mp3").exists()]
    print("clips", len(rows), flush=True)
    P = screen(a.ckpt, [str(Path(a.clips) / f"fs_{r['fs_id']}.mp3") for r in rows]); vi = [LABELS.index(c) for c in VOICE]
    voice_ok = P[:, vi].max(1) <= VOICE_MAX
    tgt = np.array([P[i, LABELS.index(r["label"])] for i, r in enumerate(rows)])
    keep = np.zeros(len(rows), bool)
    for lab in {r["label"] for r in rows}:
        ii = np.array([i for i, r in enumerate(rows) if r["label"] == lab and voice_ok[i]])
        if len(ii): keep[ii[tgt[ii] >= np.quantile(tgt[ii], LOW_Q)]] = True
    out = []
    for i in np.flatnonzero(keep):
        r = rows[i]
        out.append({"uid": f"fs:{r['fs_id']}", "path": (Path(a.clips) / f"fs_{r['fs_id']}.mp3").as_posix(), "leaf": r["label"], "legacy": r["label"],
                    "rec": f"fs:{r['fs_id']}", "src": "freesound", "licence": r["license"], "author": r["username"], "split": "train"})
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print("voice-screened out", int((~voice_ok).sum()), "STEMS", len(out), dict(collections.Counter(r["leaf"] for r in out)), flush=True)


if __name__ == "__main__": main()
