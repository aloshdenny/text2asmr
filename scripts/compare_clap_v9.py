#!/usr/bin/env python3
"""v8.6 vs v9 (and v9-base) on the same held-out people, plus the base dataset's event test split -> markdown.

People: preds_<split>.npz from train_clap_v8.py --eval-only --save-preds (uids, P, Y, M). Every model must have been
scored on the same rows. Macro AP over legacy labels with >= 3 positives and negatives; the CI resamples
recordings (rec_of(uid)) with replacement, 2,000 times, and recomputes both models' macro AP on each draw.
Events: preds_events_test.npz from train_clap_v9.py --eval-only (PF leaf, PL legacy, with masks).

  python compare_clap_v9.py --people v8.6=D:/t2a/clap_v86/eval_v86 v9-base=.../eval_v9base v9=.../eval_v9 \\
      --events v8.6=.../events_v86 v9-base=.../events_v9base v9=.../events_v9 --out compare_v9.md
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_clap_v8 import rec_of


def aps(Y, M, P, names, keep=None, min_pos=3):
    from sklearn.metrics import average_precision_score
    Y = Y >= 0.5; M = M > 0; out = {}
    for j, c in enumerate(names):
        if keep is not None and c not in keep: continue
        k = M[:, j]
        if Y[k, j].sum() >= min_pos and (~Y[k, j]).sum() >= min_pos:
            out[c] = float(average_precision_score(Y[k, j], P[k, j]))
    return out


def bootstrap(Y, M, Ps, recs, names, keep, n=2000, seed=0):
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed); ur = np.unique(recs); idx = {r: np.flatnonzero(recs == r) for r in ur}
    Yb_all = Y >= 0.5; Mb_all = M > 0; cols = [names.index(c) for c in keep]; draws = []
    for _ in range(n):
        rows = np.concatenate([idx[r] for r in rng.choice(ur, len(ur))])
        Yb, Mb = Yb_all[rows], Mb_all[rows]; per = [[] for _ in Ps]
        for j in cols:
            k = Mb[:, j]
            if Yb[k, j].sum() < 1 or (~Yb[k, j]).sum() < 1: continue
            for i, P in enumerate(Ps): per[i].append(average_precision_score(Yb[k, j], P[rows][k, j]))
        draws.append([np.mean(p) for p in per])
    return np.array(draws)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", nargs="+", required=True, help="name=dir with preds_val.npz / preds_test.npz; first is the reference")
    ap.add_argument("--events", nargs="*", default=[], help="name=dir with preds_events_test.npz")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    md = []
    people = [x.split("=", 1) for x in a.people]
    for split in ("val", "test"):
        Z = {n: np.load(Path(d) / f"preds_{split}.npz", allow_pickle=True) for n, d in people}
        ref = people[0][0]; z0 = Z[ref]; names = [str(x) for x in z0["labels"]]
        for n, z in Z.items():
            assert list(z["uids"]) == list(z0["uids"]), f"{n} was scored on other rows"
        Y, M = z0["Y"], z0["M"]; recs = np.array([rec_of(str(u)) for u in z0["uids"]])
        per = {n: aps(Y, M, z["P"], names) for n, z in Z.items()}
        keep = [c for c in names if all(c in p for p in per.values())]
        npos = {c: int(((Y[:, names.index(c)] >= 0.5) & (M[:, names.index(c)] > 0)).sum()) for c in keep}
        md += [f"## people, {split}: {len(Y)} clips, {len(set(recs))} recordings", "",
               "| class | positives | " + " | ".join(f"{n} AP" for n in Z) + " |", "|---|---|" + "---|" * len(Z)]
        for c in keep: md.append(f"| {c} | {npos[c]} | " + " | ".join(f"{per[n][c]:.3f}" for n in Z) + " |")
        macro = {n: np.mean([per[n][c] for c in keep]) for n in Z}
        md.append(f"| **macro ({len(keep)} classes)** | | " + " | ".join(f"**{macro[n]:.3f}**" for n in Z) + " |")
        D = bootstrap(Y, M, [Z[n]["P"] for n in Z], recs, names, keep)
        md.append("")
        for i, n in enumerate(Z):
            if n == ref: continue
            d = D[:, i] - D[:, 0]
            md.append(f"- {n} minus {ref}: {macro[n] - macro[ref]:+.3f}, bootstrap 95% CI {np.percentile(d, 2.5):+.3f} .. "
                      f"{np.percentile(d, 97.5):+.3f}, P({n} > {ref}) {np.mean(d > 0):.2f}")
        md.append("")
    if a.events:
        Z = {n: np.load(Path(d) / "preds_events_test.npz", allow_pickle=True) for n, d in (x.split("=", 1) for x in a.events)}
        z0 = next(iter(Z.values())); leaves = [str(x) for x in z0["leaves"]]; labels = [str(x) for x in z0["labels"]]
        md += [f"## base dataset event test split: {len(z0['uids'])} clips (FSD50K eval + AudioSet held-out tenth)", "",
               "Leaf AP (models with a leaf head):", ""]
        lf = {n: aps(z["YF"], z["MF"], z["PF"], leaves) for n, z in Z.items() if bool(z["has_leaf"])}
        md += ["| leaf | positives | " + " | ".join(lf) + " |", "|---|---|" + "---|" * len(lf)]
        for c in leaves:
            if not all(c in p for p in lf.values()): continue
            j = leaves.index(c); pos = int(((z0["YF"][:, j] >= .5) & (z0["MF"][:, j] > 0)).sum())
            md.append(f"| {c} | {pos} | " + " | ".join(f"{lf[n][c]:.3f}" for n in lf) + " |")
        md.append("| **macro** | | " + " | ".join(f"**{np.mean(list(lf[n].values())):.3f}**" for n in lf) + " |")
        src = np.array([str(u).split(":", 1)[0] for u in z0["uids"]])
        for so in sorted(set(src) - {"audioset", "fsd50k"}):      # speech/ sources: their leaves on their rows only
            k = src == so; sl = {n: aps(z["YF"][k], z["MF"][k], z["PF"][k], leaves) for n, z in Z.items() if bool(z["has_leaf"])}
            md += ["", f"Leaf AP on {so} test rows only ({int(k.sum())} clips):", "",
                   "| leaf | positives | " + " | ".join(sl) + " |", "|---|---|" + "---|" * len(sl)]
            for c in leaves:
                if not all(c in p for p in sl.values()): continue
                j = leaves.index(c); pos = int(((z0["YF"][k, j] >= .5) & (z0["MF"][k, j] > 0)).sum())
                md.append(f"| {c} | {pos} | " + " | ".join(f"{sl[n][c]:.3f}" for n in sl) + " |")
        lg = {n: aps(z["Y"], z["M"], z["PL"], labels) for n, z in Z.items()}
        keep = [c for c in labels if all(c in p for p in lg.values())]
        md += ["", "Legacy-label AP on the same clips (out-of-domain for v8.6):", "",
               "| legacy label | " + " | ".join(Z) + " |", "|---|" + "---|" * len(Z)]
        for c in keep: md.append(f"| {c} | " + " | ".join(f"{lg[n][c]:.3f}" for n in Z) + " |")
        md.append("| **macro** | " + " | ".join(f"**{np.mean([lg[n][c] for c in keep]):.3f}**" for n in Z) + " |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
