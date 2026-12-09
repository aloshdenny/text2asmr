#!/usr/bin/env python3
"""zcode's two-labeller gap windows -> legacy-label 'gap' rows appended to a --rows-file dump, after cutting any missing clips.

A legacy label is positive when both labellers named one of its leaves, negative when neither named any, and masked when
only one did (or when no leaf maps to it). Replaces the leaf-level masking in train_clap_v9.py, which cleared the wrong
index and never masked the legacy head.

  python stem_gap_rows.py   (on the research server; paths are fixed)
"""
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fuse_labels import LABELS

G = Path("D:/t2a/gapds"); X = Path("D:/t2a/exp_fp"); FF = "D:/t2a/bin/ffmpeg.exe"
ONT = Path("D:/t2a/vm_backup/w/code/ontology/ontology_v2.json")


def cut(c):
    out = G / "events" / c["out"]
    if out.exists() and out.stat().st_size > 1000: return 0
    out.parent.mkdir(parents=True, exist_ok=True); part = str(out) + ".part.flac"
    src = c["src"].replace("/mnt/d/", "D:/")
    p = subprocess.run([FF, "-nostdin", "-v", "error", "-ss", str(c["start"]), "-t", str(c["dur"]), "-i", src,
                        "-ac", "1", "-ar", "48000", "-c:a", "flac", "-y", part], capture_output=True)
    if p.returncode or not os.path.exists(part): return 1
    os.replace(part, out); return 0


def main():
    cuts = [json.loads(l) for l in open(G / "cutlist.jsonl", encoding="utf-8")]
    with ThreadPoolExecutor(10) as pool:
        failed = 0
        for i, f in enumerate(pool.map(cut, cuts)):
            failed += f
            if i % 5000 == 0: print(f"cut {i}/{len(cuts)} failed {failed}", flush=True)
    print(f"CUT_DONE {len(cuts)} failed {failed}", flush=True)
    leaf_legacy = {n["id"]: n["legacy_label"] for n in json.loads(ONT.read_text(encoding="utf-8"))["nodes"] if not n.get("group") and n["id"] != "other"}
    covered = set(leaf_legacy.values())
    gap = []
    for l in open(G / "events" / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(l); path = G / r["path"]   # manifest paths start at gapds ("events/clips/..."), cutlist paths at gapds/events
        if not (path.exists() and path.stat().st_size > 1000): continue
        pos = {leaf_legacy[x] for x in r["ontology_ids"] if x in leaf_legacy}
        one = {leaf_legacy[x] for x in r["masked_leaves"] if x in leaf_legacy} - pos
        src = r["source"]; ms = r["source_id"].rsplit("_", 1)[1]
        uid = f"{src.replace('_', ':', 1)}:{ms}" if src.startswith("tumblr_") else f"yt:{src}:{ms}"
        gap.append({"kind": "gap", "uid": uid, "path": path.as_posix(), "y": [0.9 if c in pos else 0.1 for c in LABELS],
                    "m": [0.0 if (c in one or c not in covered) else 1.0 for c in LABELS]})
    if len(gap) < 0.99 * len(cuts): raise SystemExit(f"only {len(gap)} of {len(cuts)} gap windows found on disk; rows not written")
    base = (X / "rows_v86.jsonl").read_text(encoding="utf-8").rstrip("\n")
    (X / "rows_v86_gap.jsonl").write_text(base + "\n" + "".join(json.dumps(r) + "\n" for r in gap), encoding="utf-8")
    print(f"ROWS_DONE gap {len(gap)}; positives per label", {c: sum(r['y'][j] > 0.5 for r in gap) for j, c in enumerate(LABELS)}, flush=True)


if __name__ == "__main__":
    main()
