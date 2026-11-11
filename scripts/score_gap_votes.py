#!/usr/bin/env python3
"""ASMR Board votes on the whisper-video gaps (batch 2026-11-ytwg-a, queued from fuse_gap_tags.py's tiers) against
Gemini's main leaf, the two CLAP v9 heads' top-1 and the fused tag, at the Board's legacy-label level (ontology v2
leaf -> legacy_label) and at a coarser family level (kissing + oral sounds = mouth). Per tier and per disagreement
pattern: who the listeners side with.

  python backend/sync/pull_labels.py --out crowd.jsonl --min-labels 1 --env-file ~/.t2a/asmrboard.env   # main checkout
  python score_gap_votes.py --votes crowd.jsonl --manifest ~/t2a_local/whisper/board_batch/manifest.jsonl [--min-votes 3]
"""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path

ONT = Path(__file__).resolve().parents[1] / "ontology" / "ontology_v2.json"
FAMILY = {"kissing": "mouth", "oral sounds": "mouth", "whispering": "speech", "normal speech": "speech"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--min-votes", type=int, default=3)
    a = ap.parse_args()
    legacy = {x["id"]: x.get("legacy_label") for x in json.loads(ONT.read_text())["nodes"] if not x.get("group")}
    man = {m["uid"]: m["info"] for m in map(json.loads, a.manifest.open())}
    votes = collections.defaultdict(list)
    for r in map(json.loads, a.votes.open()):
        if r.get("uid") in man and not r.get("skipped"): votes[r["uid"]].append(r.get("labels") or [])
    rows = []
    for uid, vs in votes.items():
        if len(vs) < a.min_votes: continue
        c = collections.Counter(l for v in vs for l in v)
        top, k = c.most_common(1)[0]
        info = man[uid]; leg = lambda leaf: legacy.get(leaf, leaf)
        rows.append({"uid": uid, "human": top, "share": k / len(vs), "n": len(vs), "tier": info["tier"],
                     "gemini": leg(info["gemini"]), "v9base": leg(info["v9base"][0][0]), "v9s": leg(info["v9s"][0][0]),
                     "fused": leg(info["fused_tag"]) if info.get("fused_tag") else None, "pattern": (info["gemini"], info["v9s"][0][0])})
    print(f"{len(rows)} of {len(man)} gaps have >= {a.min_votes} votes")
    if not rows: return 0
    fam = lambda x: FAMILY.get(x, x)
    for tier in ("strong", "medium", "review"):
        rs = [r for r in rows if r["tier"] == tier]
        if not rs: continue
        line = [f"{tier:<7} n={len(rs):<4}"]
        for who in ("fused", "gemini", "v9base", "v9s"):
            ok = [r for r in rs if r[who]]
            if ok: line.append(f"{who} {sum(r[who] == r['human'] for r in ok) / len(ok):.0%} (family {sum(fam(r[who]) == fam(r['human']) for r in ok) / len(ok):.0%})")
        print("  " + " | ".join(line))
    print("human majority labels:", collections.Counter(r["human"] for r in rows).most_common(10))
    print("review patterns (Gemini leaf, v9s leaf) -> what listeners heard:")
    by = collections.defaultdict(list)
    for r in rows:
        if r["tier"] == "review": by[r["pattern"]].append(r["human"])
    for p, hs in sorted(by.items(), key=lambda x: -len(x[1]))[:12]:
        print(f"  {p}: {collections.Counter(hs).most_common(3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
