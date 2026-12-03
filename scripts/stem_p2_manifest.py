#!/usr/bin/env python3
"""Stems phase 2: the trainer's stem manifest = the Gemini-checked new windows (stem_p2_finalize.py --out) + the creators'
pool stems that phase 1 held back (licence "creator, no consent" in stems_pool.jsonl; every onboarded creator has since
signed the training-data petition, so they enter as "creator, consented").

Held-out recordings never enter, checked by recording id (train_clap_v8.rec_of): every uid in the held-out labels, the
gold kit keys, and the external check (gate_ext48: FSD50K ids are Freesound ids, so "fs:<id>" rows are dropped too).
Pool stems outside the train split are dropped as well. The cleared (CC0 / CC-BY) Freesound pool stems pass through, so
this one file replaces stems_pool.jsonl in the phase-2 runs. Then a cap per creator (uploader, channel, or recording when
neither is known) per leaf, and per creator overall, for diversity; the cut is random (seeded).

  python stem_p2_manifest.py --new stems_p2_new.jsonl --pool stems_pool.jsonl --held held_labels.jsonl \\
      --held-keys asmr_gold_1.key.jsonl asmr_gold_2.key.jsonl --ext gate_ext48_clips.json --yt-meta ytc/meta_slim.jsonl \\
      --cap-leaf 40 --cap-creator 150 --out stems_p2.jsonl --counts counts_manifest.json
"""
from __future__ import annotations
import argparse, json, random, re
from collections import Counter, defaultdict
from pathlib import Path


def rec_of(uid: str) -> str:          # same as train_clap_v8.rec_of
    return uid.rsplit(":", 1)[0] if uid.startswith("yt:") else re.sub(r"_\d+$", "", uid)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True); ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--held", type=Path, nargs="*", default=[]); ap.add_argument("--held-keys", type=Path, nargs="*", default=[])
    ap.add_argument("--ext", type=Path, default=None); ap.add_argument("--yt-meta", type=Path, default=None)
    ap.add_argument("--cap-leaf", type=int, default=40); ap.add_argument("--cap-creator", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--counts", type=Path, required=True)
    a = ap.parse_args()
    held = set()
    for f in a.held + a.held_keys:
        for l in open(f, encoding="utf-8"):
            held.add(rec_of(json.loads(l)["uid"]))
    held_vid = {h.split(":")[1] for h in held if h.startswith("yt:")}
    ext_fs = set()
    if a.ext:
        for c in json.loads(a.ext.read_text()):
            if c["uid"].startswith("fsd50k/"): ext_fs.add(c["uid"].split("/")[1])
    chan = {}
    if a.yt_meta:
        for l in open(a.yt_meta, encoding="utf-8"):
            m = json.loads(l); chan[m["id"]] = m.get("channel") or m.get("uploader")
    st = Counter(); rows = []
    for l in open(a.new, encoding="utf-8"):
        rows.append(json.loads(l))
    for l in open(a.pool, encoding="utf-8"):
        r = json.loads(l)
        if r.get("split", "train") != "train": st["pool_not_train"] += 1; continue
        if r.get("licence") != "creator, no consent":          # cleared Freesound pool stems pass through unchanged
            rows.append({**r, "src": "pool:" + r.get("src", "")}); continue
        u = r["uid"]
        grp = (chan.get(u.split(":")[1]) or rec_of(u)) if u.startswith("yt:") else u.split("/")[0]
        rows.append({**r, "licence": "creator, consented", "src": "pool:" + r.get("src", ""), "group": grp, "author": grp,
                     "rec": rec_of(u)})
    keep = []
    for r in rows:
        u = str(r["uid"]); rec = r.get("rec") or rec_of(u)
        if rec in held or rec_of(u) in held: st["held_rec"] += 1; continue
        if u.startswith("yt:") and u.split(":")[1] in held_vid: st["held_video"] += 1; continue
        if u.startswith("fs:") and u.split(":")[1] in ext_fs: st["gate_ext48"] += 1; continue
        keep.append(r)
    rng = random.Random(0); rng.shuffle(keep)
    n_lc, n_c, out = Counter(), Counter(), []
    for r in keep:
        g = (r.get("src", "").split(":")[0], r.get("group") or r.get("author") or r.get("rec") or r["uid"])
        if n_lc[(g, r["leaf"])] >= a.cap_leaf: st["cap_leaf"] += 1; continue
        if n_c[g] >= a.cap_creator: st["cap_creator"] += 1; continue
        n_lc[(g, r["leaf"])] += 1; n_c[g] += 1; out.append(r)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in out: fh.write(json.dumps(r) + "\n")
    by = defaultdict(Counter)
    for r in out: by[r["leaf"]][r["src"]] += 1
    a.counts.write_text(json.dumps({"dropped": dict(st), "kept": len(out), "per_leaf_source": {k: dict(v) for k, v in sorted(by.items())}}, indent=1))
    print(len(out), "stems;", dict(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
