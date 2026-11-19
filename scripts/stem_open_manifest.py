#!/usr/bin/env python3
"""Open-data stems: single-sound clips from aoxo/t2a-base-ds events/ (FSD50K + AudioSet) as stem_mixer.py rows.

A clip counts as a stem when every source label on it (room labels such as "Inside, small room" aside) maps to the same
ontology leaf set. In other words, the people who labelled it heard one kind of sound. FSD50K labels are per clip, so its
stems are close to clean. AudioSet labels only say a sound occurs somewhere in the 10 s, so its rows are candidates
(src "audioset"): use them for research runs only, and check them by ear or with a model before trusting them.

Licence classes (the "licence" field, for --licences / --stem-licences):
  CC0, CC-BY            FSD50K clips with these Freesound licences: fine for commercial models (CC-BY needs attribution)
  CC-BY-NC, Sampling+   FSD50K, non-commercial only
  AudioSet-research     AudioSet: labels CC BY 4.0, audio is YouTube with rights held by the uploaders, research use only
Clips that are in the external trigger check (gate_ext48 clips.json, uids fsd50k/<id>) are dropped so it stays held out.

  python stem_open_manifest.py --manifest <base-ds>/events/manifest.jsonl --ontology <base-ds>/ontology_v2.json \\
      --root <base-ds> --external D:/t2a/gate_ext48/clips.json --out D:/t2a/stems/stems_open.jsonl
"""
from __future__ import annotations
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

ENV = {"Inside, small room", "Inside, large room or hall", "Inside, public space", "Outside, urban or manmade",
       "Outside, rural or natural", "Reverberation", "Echo", "Noise", "Environmental noise", "Static", "Background noise"}
LIC = {"CC0-1.0": "CC0", "CC-BY": "CC-BY", "CC-BY-NC": "CC-BY-NC", "Sampling+": "Sampling+"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True); ap.add_argument("--ontology", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="folder that holds events/ (paths in the manifest are relative to it)")
    ap.add_argument("--external", type=Path, default=None)
    ap.add_argument("--sources", default="fsd50k,audioset")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    onto = json.loads(a.ontology.read_text())
    legacy = {n["id"]: n["legacy_label"] for n in onto["nodes"] if not n.get("group")}
    name2leaf = defaultdict(set)
    for n in onto["nodes"]:
        for x in n.get("audioset", []) if not n.get("group") else []: name2leaf[x["name"]].add(n["id"])
    ext = set()
    if a.external and a.external.exists():
        ext = {c["uid"].split("/", 1)[1] for c in json.loads(a.external.read_text()) if c["uid"].startswith("fsd50k/")}
    keep_src = set(a.sources.split(","))
    stats = Counter(); n = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for l in open(a.manifest, encoding="utf-8"):
            r = json.loads(l)
            if r["source"] not in keep_src: continue
            if r["source"] == "fsd50k" and r["source_id"] in ext: stats["external"] += 1; continue
            labs = [s for s in r["source_labels"] if s not in ENV]
            sets = {frozenset(name2leaf.get(s, ())) for s in labs}
            if len(sets) != 1 or not next(iter(sets)): stats["mixed"] += 1; continue
            leaves = sorted(next(iter(sets)))
            lic = LIC.get(r["licence"], "AudioSet-research") if r["source"] == "fsd50k" else "AudioSet-research"
            for lf in leaves:      # "Squish" feeds squishing and lotion: one row per leaf, same audio
                fh.write(json.dumps({"path": str(a.root / r["path"]), "uid": f"{r['source']}:{r['source_id']}", "leaf": lf,
                                     "legacy": legacy[lf], "licence": lic, "split": r["split"], "src": r["source"],
                                     "dur_ms": int(r["duration"] * 1000)}) + "\n")
                stats[f"{r['source']}:{lic}"] += 1; n += 1
    print(f"{n} stem rows -> {a.out}", dict(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
