#!/usr/bin/env python3
"""Stems phase 2: map aoxo/asmr-yt-chapters chapter titles (or the video title, for single-trigger videos) to leaves, and
write source rows for stem_cut_windows.py (hf = "aoxo/asmr-yt-chapters::audio/<id>.flac", start_s / end_s).

A title qualifies for a leaf when one leaf rule matches it and no other sound word is left once the leaf's own words are
taken out (so "Mic Brushing + Soft Mouth Sounds" is skipped as two sounds). Silent visual triggers (hand movements,
visuals, focus games) don't count as a second sound. Videos are dropped by id when they are held out: every yt recording
in the held-out labels (the gold kits come from them) and the gold kit keys; also titles with minor-coded words.

  python stem_ytc_sources.py --meta ytc/meta_slim.jsonl --labels ytc/labels/video --held held_labels.jsonl \\
      --held-keys asmr_gold_1.key.jsonl asmr_gold_2.key.jsonl --out ytc_sources.jsonl
"""
from __future__ import annotations
import argparse, json, re
from collections import Counter
from pathlib import Path

MIC = r"(?:mic|mics|microphone|microphones)"
RULES = [   # (leaf, regex); first match wins, but a title matching two leaves is skipped
    ("mic_brushing", rf"{MIC}\s*brush\w*|brush\w*\s+(?:the\s+|on\s+the\s+|your\s+)?{MIC}|fluffy\s+{MIC}\s+brush\w*"),
    ("mic_scratching", rf"{MIC}\s*scratch\w*|scratch\w*\s+(?:the\s+|on\s+the\s+)?{MIC}"),
    ("mic_cover", rf"{MIC}\s*(?:cover|foam|windscreen|sponge|muff)\w*|(?:foam|sponge|windscreen|fluffy|furry)\s+{MIC}(?:\s+cover)?|{MIC}\s+cover"),
    ("mic_touching", rf"{MIC}\s*(?:touch|tap|rub|pump|squeez|grip|handl|press|pat|massag|gripping|holding)\w*|"
                     rf"(?:touch|tap|rub|pump|squeez|grip|handl|press|pat)\w*\s+(?:the\s+|on\s+the\s+)?{MIC}|brain massage"),
    ("kissing", r"\bkiss(?:es|ing|y)?\b"),
    ("lip_smacking", r"lips?\s*smack\w*|smack\w*\s+lips?"),
    ("tongue_clicking", r"tongue\s*click\w*|click\w*\s+tongue|tongue\s*cluck\w*"),
    ("licking_sucking", r"ear\s*lick\w*|ear\s*eat\w*|\blick(?:ing|s)?\b(?!.*page)|lollipop|\bsucking\b"),
    ("wet_mouth", r"(?:wet|soft|sticky|intense|tingly)?\s*mouth\s*(?:sounds?|noises?)|tongue\s*swirl\w*|spit\s*paint\w*|mic\s*bit\w*|mouth\s*sounds?"),
    ("finger_flicking_snapping", r"finger\w*\s*(?:flick|snap|flutter)\w*|flick\w*\s+fingers?|snapping\s+fingers|\bflicking\b|\bsnapping\b(?!.*(?:soap|foam|crunch))"),
    ("comb_card_riffling", r"comb\s*(?:teeth|riffl|strum|pluck)\w*|card\s*(?:shuffl|riffl)\w*|shuffl\w*\s+(?:the\s+)?cards|riffl\w*|deck\s+of\s+cards|playing\s+cards"),
    ("nail_tapping", r"nails?\s*tap\w*|tap\w*\s+(?:with\s+)?(?:my\s+|long\s+|acrylic\s+)?nails?|acrylic\s+nails?|long\s+nails?\s+tap\w*"),
]
NOT = {"kissing": re.compile(r"ginger\s+kiss|kiss\s+makeup|\bkiss\b\s+(?:tea|band)", re.I),
       "finger_flicking_snapping": re.compile(r"candle|lighter|flick(?:er|ering)", re.I),
       "licking_sucking": re.compile(r"page|magazine|comic|book|finger\s+lick|clicky|blackhead", re.I)}
OTHER = re.compile(r"brush|scratch|tap(?:ping|s)?\b|crinkl|tape\b|spray|paper|page|typing|keyboard|writ|cut|scissor|water|liquid|"
                   r"pour|fabric|plastic|tingle\s*tube|purr|whisper|talk|speak|cream|lotion|slime|foam|sponge|crunch|eat|chew|"
                   r"click|comb|card|kiss|lip|tongue|mouth|lick|nail|mic\b|microphone|flick|snap|rain|fire|massage|rub|peel|"
                   r"glass|wood|squish|sticky|bubble|cork|wrap|velcro|clay|soap|music|breath", re.I)
SILENT = re.compile(r"hand\s*movements?|visuals?|focus\s*games?|light\s*trigger|follow\s*(?:the\s+)?instructions|no\s*talking|"
                    r"asmr|\bsounds?\b|\bsoft\b|\bslow\b|\bfast\b|\bintense\b|\bgentle\b|layered|loop", re.I)
MINOR = re.compile(r"\b(teen\w*|high ?school\w*|school ?girl\w*|under-?age|minors?|loli\w*|age ?play\w*|little (girl|boy)|"
                   r"child\w*|kids?|toddler\w*|bab(y|ies)|step-?(daughter|son)|incest\w*)\b", re.I)


def leaf_of(title: str) -> str | None:
    hits = []
    for leaf, rx in RULES:
        m = list(re.finditer(rx, title, re.I))
        if m and not (leaf in NOT and NOT[leaf].search(title)): hits.append((leaf, m))
    if not hits: return None
    leaves = {l for l, _ in hits}
    if len(leaves) > 1:   # mic leaves nest (e.g. "mic brushing" also says mic); keep the most specific one if all are mic leaves
        if leaves <= {"mic_brushing", "mic_scratching", "mic_cover", "mic_touching"} and len(leaves) == 2 and "mic_cover" in leaves:
            hits = [h for h in hits if h[0] != "mic_cover"]
        else: return None
    leaf, ms = hits[0]
    rest = title
    for m in ms: rest = rest.replace(m.group(0), " ")
    rest = SILENT.sub(" ", rest)
    if OTHER.search(rest): return None
    return leaf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, required=True); ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--held", type=Path, nargs="*", default=[]); ap.add_argument("--held-keys", type=Path, nargs="*", default=[])
    ap.add_argument("--repo", default="aoxo/asmr-yt-chapters")
    ap.add_argument("--edge-s", type=float, default=20.0, help="skip this much at each end of a single-trigger video")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    held = set()
    for f in a.held + a.held_keys:
        for l in open(f, encoding="utf-8"):
            u = json.loads(l)["uid"]
            if u.startswith("yt:"): held.add(u.split(":")[1])
    labels = {p.stem: json.loads(p.read_text()) for p in a.labels.glob("*.json")}
    st = Counter(); n = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for l in open(a.meta, encoding="utf-8"):
            d = json.loads(l); vid = d["id"]; lab = labels.get(vid, {})
            if vid in held: st["held"] += 1; continue
            if MINOR.search(d.get("title") or ""): st["minor_words"] += 1; continue
            dur = float(d.get("duration") or lab.get("duration_s") or 0)
            chs = d.get("chapters") or []
            segs = ([(c.get("title") or "", float(c["start_time"]), float(c["end_time"])) for c in chs] if chs
                    else [(d.get("title") or "", a.edge_s, dur - a.edge_s)])
            chan = d.get("channel") or lab.get("channel") or d.get("uploader") or "?"
            for title, s, e in segs:
                lf = leaf_of(title)
                if not lf or e - s < 6: continue
                fh.write(json.dumps({"uid": f"yt:{vid}", "rec": f"yt:{vid}", "hf": f"{a.repo}::audio/{vid}.flac", "leaf": lf,
                                     "start_s": round(s, 2), "end_s": round(e, 2), "title": title, "video_title": d.get("title"),
                                     "licence": "creator, consented", "src": "asmr-yt-chapters", "author": chan, "group": chan,
                                     "url": f"https://www.youtube.com/watch?v={vid}&t={int(s)}s"}) + "\n")
                st[lf] += 1; n += 1
    print(n, "sources", dict(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
