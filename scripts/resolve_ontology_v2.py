#!/usr/bin/env python3
"""Ontology v2: resolve each leaf's AudioSet display names to MIDs (AudioSet's official ontology.json) and to FSD50K
labels (FSD50K's vocabulary.csv, matched by MID). A name that does not resolve exactly is dropped, never guessed.

  python resolve_ontology_v2.py --draft ~/text2asmr-shared/ontology_v2.json --audioset-ontology ontology.json \\
      --audioset-classes class_labels_indices.csv --fsd50k-vocab vocabulary.csv --out ontology/ontology_v2.json

Each leaf gains:
  audioset            [{name, mid, labelled}]: labelled = the MID is one of AudioSet's 527 labelled classes (only
                      those have clips); the ontology has more names than labels (Snap, Velcro, Fizz)
  audioset_unresolved display names from the draft that are not in ontology.json
  fsd50k              FSD50K label names with the same MIDs
External clips carrying a CHILD_MIDS label never enter the base dataset (content filter: no child voices next to an
intimate-voice model's classes); the list is written into the file so the dataset build reads it from one place.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

# Reassignments made after reading AudioSet's own class descriptions; each is reported in the file's notes.
MOVE = {"Clicking": ("tongue_clicking", "clicking",
                     "AudioSet 'Clicking' is 'a gentle impact between small hard objects', not a tongue click: it is mapped "
                     "to clicking (buttons, pens, latches), whose own 'Click' does not resolve. Rolling it up to oral "
                     "sounds would have taught the oral label mechanical clicks.")}
CHILD = ["Child speech, kid speaking", "Babbling", "Children shouting", "Baby laughter", "Baby cry, infant cry",
         "Child singing", "Children playing", "Music for children", "Lullaby"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", type=Path, required=True)
    ap.add_argument("--audioset-ontology", type=Path, required=True)
    ap.add_argument("--audioset-classes", type=Path, required=True, help="class_labels_indices.csv (the 527 labelled classes)")
    ap.add_argument("--fsd50k-vocab", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ont = json.loads(a.audioset_ontology.read_text())
    mid_of = {n["name"]: n["id"] for n in ont}
    labelled = {r["mid"] for r in csv.DictReader(open(a.audioset_classes, encoding="utf-8"))}
    fsd = {r[2]: r[1] for r in csv.reader(open(a.fsd50k_vocab, encoding="utf-8"))}
    d = json.loads(a.draft.read_text())
    leaves = {n["id"]: n for n in d["nodes"] if not n.get("group")}
    moved = []
    for name, (src, dst, why) in MOVE.items():
        if name in leaves[src]["audioset"]:
            leaves[src]["audioset"].remove(name); leaves[dst]["audioset"].append(name); moved.append(why)
    for n in leaves.values():
        names = n.pop("audioset")
        n["audioset"] = [{"name": x, "mid": mid_of[x], "labelled": mid_of[x] in labelled} for x in names if x in mid_of]
        n["audioset_unresolved"] = [x for x in names if x not in mid_of]
        n["fsd50k"] = [fsd[m["mid"]] for m in n["audioset"] if m["mid"] in fsd]
    d["version"] = "2.1"
    d["resolved"] = {"audioset_ontology": "github.com/audioset/ontology ontology.json (632 classes)",
                     "audioset_labels": "class_labels_indices.csv (527 labelled classes)",
                     "fsd50k": "FSD50K vocabulary.csv (200 classes, AudioSet MIDs)"}
    d["notes"] += (" Resolution (v2.1): names resolved exactly against AudioSet's ontology.json; unresolved names kept in "
                   "audioset_unresolved and unused. " + " ".join(moved))
    d["exclude_audioset"] = [{"name": x, "mid": mid_of[x]} for x in CHILD]
    d["legacy_labels"] = sorted({n["legacy_label"] for n in leaves.values()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    for n in leaves.values():
        print(f"{n['id']:17} {n['legacy_label']:20} as={[m['name'] + ('' if m['labelled'] else '*') for m in n['audioset']]} "
              f"fsd={n['fsd50k']} drop={n['audioset_unresolved']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
