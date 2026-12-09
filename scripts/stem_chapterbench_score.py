#!/usr/bin/env python3
"""Score ChapterBench predictions. Per label: AP over windows (positives = windows of chapters the creator titled with that
sound, negatives = windows of chapters titled with another of our sounds; untitled chapters are not used). Macro over labels with
>= --min-chapters positive chapters. Paired differences bootstrap over videos.
  python stem_chapterbench_score.py --dir chapter_test/ --models a_s0,a_s1,b_s0,b_s1 --pairs "a_s0+a_s1-vs-b_s0+b_s1" """
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from sklearn.metrics import average_precision_score as aps
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--models", required=True); ap.add_argument("--pairs", default="")
ap.add_argument("--min-chapters", type=int, default=5); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--exclude-channels", type=Path, default=None, help="file of channel names (one per line) whose windows are dropped, e.g. channels that also supplied training chapters")
a = ap.parse_args()
D = Path(a.dir); rows = [json.loads(l) for l in open(D / "chapterbench.jsonl")]; keep = np.arange(len(rows))
if a.exclude_channels:
    drop = {l.strip() for l in open(a.exclude_channels, encoding="utf-8") if l.strip()}
    keep = np.array([i for i, r in enumerate(rows) if r["channel"] not in drop]); rows = [rows[i] for i in keep]
lab = np.array([r["label"] for r in rows]); vid = np.array([r["video"] for r in rows]); chap = np.array([(r["video"], r["chapter"]) for r in rows], dtype=object)
nch = {l: len({(r["video"], r["chapter"]) for r in rows if r["label"] == l}) for l in set(lab)}
LS = [l for l in LABELS if nch.get(l, 0) >= a.min_chapters]
names = a.models.split(","); P = {n: dict(np.load(D / "preds" / f"{n}.npz"))["p"][keep] for n in names}


def macro(n, idx=None, per=False):
    idx = np.arange(len(rows)) if idx is None else idx; out = {}
    for l in LS:
        y = lab[idx] == l
        if 0 < y.sum() < len(y): out[l] = aps(y, P[n][idx, LABELS.index(l)])
    return out if per else float(np.mean(list(out.values())))


res = {"labels": LS, "chapters_per_label": {l: nch[l] for l in LS}, "n_windows": len(rows), "models": {n: round(macro(n), 3) for n in names},
       "per_label": {n: {k: round(v, 3) for k, v in macro(n, per=True).items()} for n in names}, "paired": {}}
uv = np.unique(vid); by = {v: np.flatnonzero(vid == v) for v in uv}
for pr in [x for x in a.pairs.split(",") if x]:
    A, B = [x.split("+") for x in pr.split("-vs-")]; rng = np.random.default_rng(0); ds = []
    for _ in range(a.boot):
        idx = np.concatenate([by[v] for v in rng.choice(uv, len(uv))]); ds.append(np.mean([macro(n, idx) for n in B]) - np.mean([macro(n, idx) for n in A]))
    res["paired"][pr] = {"diff": round(float(np.mean([macro(n) for n in B]) - np.mean([macro(n) for n in A])), 3), "ci95": [round(float(x), 3) for x in np.percentile(ds, [2.5, 97.5])]}
print(json.dumps(res, indent=1))
