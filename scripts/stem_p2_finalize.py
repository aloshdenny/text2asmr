#!/usr/bin/env python3
"""Stems phase 2: join the cut windows, the VAD pass and the Gemini check into the trainer's stem manifest, count stems per
leaf and source before and after the check, and build the spot-check listening page.

  python stem_p2_finalize.py --vad win_fs_vad.jsonl win_ytc_vad.jsonl --raw win_fs.jsonl win_ytc.jsonl \\
      --check gemini_check.jsonl --server-root D:/t2a/stems/p2/win --local-root win \\
      --out stems_p2.jsonl --counts counts_p2.json --page <dir>/index.html --per-leaf-page 20
Rows in --out carry server paths (--local-root is swapped for --server-root) and the stem_mixer.py fields.
"""
from __future__ import annotations
import argparse, html, json, random, shutil
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))


def server_path(p: str, local_root: str, server_root: str) -> str:
    rel = Path(p).resolve().relative_to(Path(local_root).resolve()).as_posix()
    out = server_root.rstrip("/") + "/" + rel
    return out.replace("/", "\\") if server_root[1:3] == ":/" else out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, nargs="+", required=True, help="cut windows before VAD")
    ap.add_argument("--vad", type=Path, nargs="+", required=True, help="windows after VAD")
    ap.add_argument("--check", type=Path, nargs="+", required=True)
    ap.add_argument("--local-root", required=True); ap.add_argument("--server-root", required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--counts", type=Path, required=True)
    ap.add_argument("--page", type=Path, default=None); ap.add_argument("--per-leaf-page", type=int, default=20)
    a = ap.parse_args()
    from stem_mixer import leaf_legacy
    legacy = leaf_legacy()
    raw = [json.loads(l) for f in a.raw for l in open(f, encoding="utf-8")]
    vad = {(r["uid"], r["leaf"]): r for f in a.vad for l in open(f, encoding="utf-8") if (r := json.loads(l))}
    chk = {}
    for f in a.check:
        for l in open(f, encoding="utf-8"):
            c = json.loads(l)
            if "pass" in c: chk[(c["uid"], c["leaf"])] = c
    cnt = defaultdict(Counter); reasons = defaultdict(Counter); kept = []
    for r in raw:
        k = (r["uid"], r["leaf"]); s = r["src"]
        cnt[(r["leaf"], s)]["cut"] += 1
        if k not in vad: continue
        cnt[(r["leaf"], s)]["vad"] += 1
        c = chk.get(k)
        if not c: cnt[(r["leaf"], s)]["unchecked"] += 1; continue
        cnt[(r["leaf"], s)]["checked"] += 1
        reasons[r["leaf"]][c["reason"].split(":")[0]] += 1
        if c["reason"].startswith("reassigned"): cnt[(r["leaf"], s)]["reassigned_out"] += 1
        if not c["pass"]: continue
        lf = c.get("final_leaf") or r["leaf"]
        cnt[(lf, s)]["pass"] += 1
        row = {**vad[k], "leaf": lf, "legacy": legacy.get(lf, "something else"), "intended_leaf": r["leaf"],
               "gemini_sounds": c.get("sounds"), "gemini_main": c.get("main"),
               **({"reassigned": True} if c["reason"].startswith("reassigned") else {}), "local_path": r["path"],
               "path": server_path(r["path"], a.local_root, a.server_root)}
        kept.append(row)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in kept: fh.write(json.dumps({k: v for k, v in r.items() if k != "local_path"}) + "\n")
    out = {"per_leaf_source": {f"{l}|{s}": dict(c) for (l, s), c in sorted(cnt.items())},
           "fail_reasons": {l: dict(c) for l, c in reasons.items()}, "kept": len(kept)}
    a.counts.write_text(json.dumps(out, indent=1))
    print(len(kept), "stems kept")
    if a.page:
        clips = a.page.parent / "clips"; clips.mkdir(parents=True, exist_ok=True)
        by = defaultdict(list)
        for r in kept: by[r["leaf"]].append(r)
        rng = random.Random(0); parts = []
        for lf in sorted(by):
            pick = rng.sample(by[lf], min(a.per_leaf_page, len(by[lf])))
            items = []
            for r in pick:
                dst = clips / lf / Path(r["local_path"]).name; dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists(): shutil.copy2(r["local_path"], dst)
                src = r.get("source_url") or ""
                items.append(f'<li><audio controls preload="none" src="clips/{html.escape(lf)}/{html.escape(dst.name)}"></audio>'
                             f'<span class="m">{html.escape(r["src"])} · {html.escape(str(r.get("author") or ""))} · {html.escape(r.get("licence") or "")}'
                             f' · Gemini: {html.escape(", ".join(r.get("gemini_sounds") or []))}'
                             + (f' · <a href="{html.escape(src)}" target="_blank" rel="noopener">source</a>' if src else "")
                             + (f'<br>{html.escape(r.get("title") or "")}' if r.get("title") else "") + "</span></li>")
            parts.append(f'<section><h2>{html.escape(lf)} <small>({len(by[lf])} kept, {len(pick)} shown)</small></h2><ol>{"".join(items)}</ol></section>')
        a.page.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stems phase 2 spot check</title><style>
:root{{--bg:#fff;--fg:#111;--mut:#666}}@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mut:#999}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:16px}}
h2{{margin-top:2em;border-bottom:1px solid var(--mut)}} small,.m{{color:var(--mut);font-size:13px}} li{{margin:.5em 0}}
audio{{height:32px;vertical-align:middle;margin-right:8px;max-width:100%}} a{{color:inherit}}</style></head><body>
<h1>Stems phase 2: spot check</h1><p>Random accepted stems, {a.per_leaf_page} per leaf (Gemini check passed). Not a gate: note any that
are not their leaf.</p>{"".join(parts)}</body></html>""", encoding="utf-8")
        print("page", a.page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
