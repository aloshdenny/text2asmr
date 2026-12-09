#!/usr/bin/env python3
"""Score MixBench predictions: macro AP per set over physical labels with >= --min-pos positives, per label, and paired
differences (b minus a, names joined with '+' are averaged over seeds) with a bootstrap over the mixes' main stem recording.

  python stem_mixbench_score.py --dir mixbench/ --models ctrl_mb_s0,ctrl_mb_s1,gapm_s0,gapm_s1 --pairs "ctrl_mb_s0+ctrl_mb_s1-vs-gapm_s0+gapm_s1"
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from sklearn.metrics import average_precision_score as aps

PHY = LABELS[6:17]; VOC = LABELS[:6]
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--models", required=True); ap.add_argument("--pairs", default="")
ap.add_argument("--min-pos", type=int, default=20); ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
D = Path(a.dir); rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
stems = {r["uid"]: r.get("rec") or r.get("group") or r["uid"].rsplit(":", 1)[0] for r in rd(D / "stems_bench.jsonl")}
names = a.models.split(","); P = {n: dict(np.load(D / "preds" / f"{n}.npz")) for n in names}
S = {}
for part in ("multi", "single"):
    rows = rd(D / f"{part}.jsonl"); Y = np.array([r["y"] for r in rows]) >= .5; M = np.array([r["m"] for r in rows]) > 0
    cl = np.array([stems.get(r["stems"][0], r["stems"][0]) if r["stems"] else r["id"] for r in rows])
    S[part] = (Y, M, cl)


def labels_for(part):
    Y, M, _ = S[part]; return [(c, j) for j, c in enumerate(LABELS) if c in PHY and (Y[:, j] & M[:, j]).sum() >= a.min_pos and (~Y[:, j] & M[:, j]).sum() >= a.min_pos]


def ap_label(part, p, j, idx=None):
    Y, M, _ = S[part]; k = np.flatnonzero(M[:, j]) if idx is None else idx[M[idx, j]]
    y = Y[k, j]; return aps(y, p[k, j]) if 0 < y.sum() < len(y) else np.nan


def macro(part, n, idx=None):
    return float(np.nanmean([ap_label(part, P[n][part], j, idx) for _, j in labels_for(part)]))


out = {"labels": {p: [c for c, _ in labels_for(p)] for p in S}, "models": {}, "paired": {}, "per_label": {}}
for n in names:
    out["models"][n] = {p: round(macro(p, n), 3) for p in S}
    out["per_label"][n] = {p: {c: round(float(ap_label(p, P[n][p], j)), 3) for c, j in labels_for(p)} for p in S}
for pr in [x for x in a.pairs.split(",") if x]:
    A, B = [x.split("+") for x in pr.split("-vs-")]; res = {}
    for part in S:
        _, _, cl = S[part]; ur = np.unique(cl); by = {r: np.flatnonzero(cl == r) for r in ur}; rng = np.random.default_rng(0); ds = []
        pt = np.mean([macro(part, n) for n in B]) - np.mean([macro(part, n) for n in A])
        for _ in range(a.boot):
            idx = np.concatenate([by[r] for r in rng.choice(ur, len(ur))])
            ds.append(np.mean([macro(part, n, idx) for n in B]) - np.mean([macro(part, n, idx) for n in A]))
        res[part] = {"diff": round(float(pt), 3), "ci95": [round(float(x), 3) for x in np.percentile(ds, [2.5, 97.5])]}
    out["paired"][pr] = res
print(json.dumps(out, indent=1))
