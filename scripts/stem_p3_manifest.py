#!/usr/bin/env python3
"""Stems phase 3: the phase-2 stem manifest unchanged, plus new Gemini-checked windows (stem_p2_finalize.py --out rows of the
re-judged phase-2 windows and of the phase-3 YouTube windows).

New rows pass the same held-out checks as stem_p2_manifest.py (held-out labels, gold kit keys, gate_ext48, by recording /
video id), are de-duplicated against the phase-2 manifest by uid, and are capped per creator per leaf and per creator
overall, counting the stems that creator already has in the phase-2 manifest. Every row's legacy label must equal
stem_mixer.leaf_legacy()[leaf]; the script fails if not (the 2026-12-03 "something else" bug).

  python stem_p3_manifest.py --base stems_p2.jsonl --new p2_reassigned.jsonl p3_yt.jsonl --held held_labels.jsonl \\
      --held-keys asmr_gold_1.key.jsonl asmr_gold_2.key.jsonl --ext gate_ext48_clips.json \\
      --cap-leaf 40 --cap-creator 150 --cap-leaf-for "Rithmic ASMR=120" --cap-creator-for "Rithmic ASMR=600" \\
      --max-add nail_tapping=100 mic_brushing=100 mic_scratching=100 \\
      --out stems_p3.jsonl --counts counts_p3.json
"""
from __future__ import annotations
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stem_p2_manifest import rec_of  # noqa: E402


def kv(items: list[str]) -> dict[str, int]:
    return {k: int(v) for k, v in (s.rsplit("=", 1) for s in items)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True); ap.add_argument("--new", type=Path, nargs="+", required=True)
    ap.add_argument("--held", type=Path, nargs="*", default=[]); ap.add_argument("--held-keys", type=Path, nargs="*", default=[])
    ap.add_argument("--ext", type=Path, default=None)
    ap.add_argument("--cap-leaf", type=int, default=40); ap.add_argument("--cap-creator", type=int, default=150)
    ap.add_argument("--cap-leaf-for", nargs="*", default=[], help="group=cap overrides")
    ap.add_argument("--cap-creator-for", nargs="*", default=[])
    ap.add_argument("--max-add", nargs="*", default=[], help="leaf=N: add at most N new stems to a leaf that is already at target")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--counts", type=Path, required=True)
    a = ap.parse_args()
    from stem_mixer import leaf_legacy
    legacy = leaf_legacy()
    held = set()
    for f in a.held + a.held_keys:
        for l in open(f, encoding="utf-8"): held.add(rec_of(json.loads(l)["uid"]))
    held_vid = {h.split(":")[1] for h in held if h.startswith("yt:")}
    ext_fs = set()
    if a.ext:
        for c in json.loads(a.ext.read_text()):
            if c["uid"].startswith("fsd50k/"): ext_fs.add(c["uid"].split("/")[1])
    base = [json.loads(l) for l in open(a.base, encoding="utf-8")]
    have = {r["uid"] for r in base}
    key = lambda r: (r.get("src", "").split(":")[0], r.get("group") or r.get("author") or r.get("rec") or r["uid"])
    n_lc, n_c = Counter(), Counter()
    for r in base: n_lc[(key(r), r["leaf"])] += 1; n_c[key(r)] += 1
    cl, cc = kv(a.cap_leaf_for), kv(a.cap_creator_for)
    st = Counter(); new = []
    for f in a.new:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); u = str(r["uid"]); rec = r.get("rec") or rec_of(u)
            if u in have: st["dup"] += 1; continue
            if rec in held or rec_of(u) in held: st["held_rec"] += 1; continue
            if u.startswith("yt:") and u.split(":")[1] in held_vid: st["held_video"] += 1; continue
            if u.startswith("fs:") and u.split(":")[1] in ext_fs: st["gate_ext48"] += 1; continue
            have.add(u); new.append(r)
    random.Random(0).shuffle(new)
    out = list(base); added = []; mx = kv(a.max_add); n_add = Counter()
    for r in new:
        g = key(r)
        if r["leaf"] in mx and n_add[r["leaf"]] >= mx[r["leaf"]]: st["max_add"] += 1; continue
        if n_lc[(g, r["leaf"])] >= cl.get(g[1], a.cap_leaf): st["cap_leaf"] += 1; continue
        if n_c[g] >= cc.get(g[1], a.cap_creator): st["cap_creator"] += 1; continue
        n_lc[(g, r["leaf"])] += 1; n_c[g] += 1; n_add[r["leaf"]] += 1; out.append(r); added.append(r)
    bad = [r for r in added if r.get("legacy") != legacy.get(r["leaf"], "something else")]
    if bad: raise SystemExit(f"{len(bad)} new rows carry a legacy label that does not match their leaf, e.g. {bad[0]['uid']} {bad[0]['leaf']} {bad[0].get('legacy')}")
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in out: fh.write(json.dumps(r) + "\n")
    by = defaultdict(Counter)
    for r in added: by[r["leaf"]][r["src"] + (" (reassigned)" if r.get("reassigned") else "")] += 1
    se = Counter(r["leaf"] for r in added if r["legacy"] == "something else")
    a.counts.write_text(json.dumps({"base": len(base), "added": len(added), "total": len(out), "dropped": dict(st),
                                    "added_per_leaf_source": {k: dict(v) for k, v in sorted(by.items())},
                                    "added_something_else_by_leaf": dict(se)}, indent=1))
    print(len(base), "+", len(added), "=", len(out), "stems;", dict(st), "; something-else leaves:", dict(se))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
