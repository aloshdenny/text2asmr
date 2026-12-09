#!/usr/bin/env python3
"""Real pseudo-labelled event clips -> stems for the StemMixer (idea 2: remix real spans under voices).

Source: zcode's two-labeller event clips (D:/t2a/gapds). A clip becomes a stem when both labellers named exactly one physical
legacy label and no other leaf at all (neither labeller named a voice, mouth sound or second sound). Recordings in
MixBench's exclude list never train; the trainer drops stems from held-out people's recordings as for any stem.

  python stem_gap_stems.py   (on the research server; paths are fixed)
"""
import json, collections
from pathlib import Path

G = Path("D:/t2a/gapds"); OUT = Path("D:/t2a/mixbench/stems_gap_real.jsonl")
ONT = Path("D:/t2a/vm_backup/w/code/ontology/ontology_v2.json")
PHYS = {"tapping", "scratching", "crinkling", "brushing", "liquid", "spraying", "microphone touching", "sticky",
        "fabric rustling", "paper rustling", "cutting"}
MIN_S = 0.6


def main():
    nodes = {n["id"]: n for n in json.loads(ONT.read_text(encoding="utf-8"))["nodes"] if not n.get("group") and n["id"] != "other"}
    exclude = set(Path("D:/t2a/mixbench/exclude_recs.txt").read_text().split())
    dur = {}
    for l in open(G / "cutlist.jsonl", encoding="utf-8"):
        c = json.loads(l); dur["events/" + c["out"]] = c["dur"]
    rows, seen, why = [], collections.Counter(), collections.Counter()
    for l in open(G / "events" / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(l); p = G / r["path"]
        if not (p.exists() and p.stat().st_size > 1000): why["missing"] += 1; continue
        pos = {nodes[x]["legacy_label"] for x in r["ontology_ids"] if x in nodes}
        one = {nodes[x]["legacy_label"] for x in r["masked_leaves"] if x in nodes}
        if len(pos) != 1 or not (pos <= PHYS): why["not one physical label"] += 1; continue
        if one - pos: why["a labeller named something else"] += 1; continue
        d = dur.get(r["path"], 0)
        if d < MIN_S: why["too short"] += 1; continue
        src = r["source"]; ms = r["source_id"].rsplit("_", 1)[1]
        if src.startswith("tumblr_"): uid = f"{src.replace('_', ':', 1)}:{ms}"; rec = src.replace("_", ":", 1)
        else: uid = f"yt:{src}:{ms}"; rec = f"yt:{src}"
        if rec in exclude: why["excluded rec"] += 1; continue
        leaf = next(x for x in r["ontology_ids"] if x in nodes and nodes[x]["legacy_label"] in pos)
        rows.append({"uid": uid, "path": p.as_posix(), "leaf": leaf, "legacy": next(iter(pos)), "rec": rec, "src": "gap-real",
                     "licence": "creator permission (user-stated)", "split": "train", "start_ms": 0, "end_ms": int(d * 1000),
                     "dur_ms": int(d * 1000), "vad_speech_s": 0.0})
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print("dropped", dict(why)); print("STEMS", len(rows), "recs", len({r["rec"] for r in rows}))
    print(collections.Counter(r["legacy"] for r in rows).most_common())


if __name__ == "__main__":
    main()
