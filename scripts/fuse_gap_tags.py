#!/usr/bin/env python3
"""Fuse Gemini's ontology-v2 gap labels (tag_yt_whisper_gaps.py --menu v2) with two CLAP v9 leaf heads
(clap_gap_leaves.py: v9base, v9s) into one tag per gap with a confidence tier. Tiers were set on 203 human-labelled
AudioSet/FSD50K clips (2026-11-11, ~/t2a_local/leafbench): precision there, not yet measured on ASMR gaps:
  strong  both CLAP top-1 leaves agree and Gemini names that leaf (main or extra sound)          88% (72/203 covered)
  medium  the CLAP heads agree but Gemini says something else, or Gemini's main = one head's top-1 ~73%
  medium-h  (--labels2: Gemini 4 Hydrogen, low thinking) Flash and CLAP disagree but Hydrogen's main leaf is one CLAP
          head's top-1: 60% (10/203). Hydrogen confirming strong/medium tags did NOT raise their precision there (the
          two Geminis share mistakes), so it only rescues review rows; its vote is kept on every row.
  review  anything else (Gemini alone was 35%, v9-base alone 57%): goes to review.jsonl
Gemini's free-text "other: ..." answers are counted in new_sounds.json: candidates for new ontology leaves.

  python fuse_gap_tags.py --labels gap_labels_v2.jsonl --clap gap_clap.jsonl --out-dir .
"""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path


def fuse(g: dict, base: list, s: list) -> tuple[str | None, str]:
    gm = g.get("label"); gall = [gm] + list(g.get("also") or [])
    b1, s1 = base[0][0], s[0][0]
    if b1 == s1 and b1 in gall: return b1, "strong"
    if b1 == s1: return b1, "medium"
    if gm in (b1, s1) and gm != "other": return gm, "medium"
    return None, "review"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True); ap.add_argument("--clap", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels2", type=Path, help="second Gemini labeller (gap_labels_v2_hydrogen.jsonl)")
    a = ap.parse_args()
    gem = {json.loads(l)["uid"]: json.loads(l) for l in a.labels.open()}
    gem2 = {json.loads(l)["uid"]: json.loads(l) for l in a.labels2.open()} if a.labels2 and a.labels2.exists() else {}
    clap = collections.defaultdict(dict)
    for l in a.clap.open():
        r = json.loads(l); clap[r["uid"]][r["ckpt"]] = r["top"]
    tiers, tags, new = collections.Counter(), collections.Counter(), collections.Counter()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / "gap_tags.jsonl").open("w") as out, (a.out_dir / "review.jsonl").open("w") as rev:
        for uid, g in gem.items():
            for d in g.get("other_desc") or []: new[d] += 1
            c = clap.get(uid, {})
            if "v9base" not in c or "v9s" not in c: continue
            tag, tier = fuse(g, c["v9base"], c["v9s"])
            h = gem2.get(uid)
            if tier == "review" and h and h.get("label") not in (None, "other") and h["label"] in (c["v9base"][0][0], c["v9s"][0][0]):
                tag, tier = h["label"], "medium-h"
            row = {"uid": uid, "tag": tag, "tier": tier, "gemini": g.get("label"), "gemini_also": g.get("also"),
                   "v9base": c["v9base"][:3], "v9s": c["v9s"][:3],
                   **({"hydrogen": h.get("label"), "hydrogen_also": h.get("also")} if h else {}), "other_desc": g.get("other_desc"), "dur": g.get("dur")}
            (rev if tier == "review" else out).write(json.dumps(row) + "\n")
            tiers[tier] += 1
            if tag: tags[(tag, tier)] += 1
    json.dump(new.most_common(), open(a.out_dir / "new_sounds.json", "w"), indent=0)
    n = sum(tiers.values())
    print(f"{n} gaps fused: " + ", ".join(f"{k} {v} ({v / max(n, 1):.0%})" for k, v in tiers.most_common()))
    print("top tags:", [(f"{t}/{tier}", k) for (t, tier), k in tags.most_common(15)])
    print("new-sound candidates:", new.most_common(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
