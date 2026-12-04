#!/usr/bin/env python3
"""Stems phase 3: source rows for stem_cut_windows.py from creator-consented YouTube downloads (audio + yt-dlp info.json).

Leaves: a chaptered video's chapter titles are mapped with stem_ytc_sources.leaf_of (one sound per chapter, as in phase 2);
a video without a mapped chapter takes the leaf hint from the consent list (--hints, "<leaf>\\t<url>" or "<leaf>\\t<id>")
and its whole length minus --edge-s at each end. Titles, chapter titles and descriptions with minor-coded words skip the
video. Held-out videos (--held-vids) are skipped. Long spans are split into --chunk-s pieces so stem_cut_windows.py's
--per-source cap spreads the windows over the whole video; group is the video id (per-video cap via --per-group) and
author the channel (credits and the manifest's per-creator cap).

  python stem_yt_p3_sources.py --dl dl --hints hints.tsv --held-vids held_vids.txt --out p3_sources.jsonl
"""
from __future__ import annotations
import argparse, json, re
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stem_ytc_sources import leaf_of, MINOR  # noqa: E402

AUDIO = {".m4a", ".webm", ".opus", ".mp4", ".mp3", ".ogg"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", type=Path, required=True); ap.add_argument("--hints", type=Path, required=True)
    ap.add_argument("--held-vids", type=Path, default=None)
    ap.add_argument("--edge-s", type=float, default=20.0); ap.add_argument("--chunk-s", type=float, default=60.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    hints = {}
    for l in open(a.hints, encoding="utf-8"):
        if not l.strip() or l.startswith("#"): continue
        lf, u = l.rstrip("\n").split("\t")[:2]
        m = re.search(r"(?:v=|^)([\w-]{11})$", u.strip()); hints[m.group(1) if m else u.strip()] = lf
    held = set(Path(a.held_vids).read_text().split()) if a.held_vids else set()
    st = Counter(); n = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for info in sorted(a.dl.glob("*.info.json")):
            d = json.loads(info.read_text()); vid = d["id"]
            audio = next((p for p in a.dl.glob(vid + ".*") if p.suffix in AUDIO), None)
            if audio is None: st["no_audio"] += 1; continue
            if vid in held: st["held"] += 1; print("held", vid); continue
            chs = d.get("chapters") or []
            texts = [d.get("title") or "", d.get("description") or ""] + [c.get("title") or "" for c in chs]
            if any(MINOR.search(t) for t in texts):
                st["minor_words"] += 1; print("minor-coded words, skipped:", vid, d.get("title")); continue
            dur = float(d.get("duration") or 0); chan = d.get("channel") or d.get("uploader") or "?"
            segs = [(c.get("title") or "", leaf_of(c.get("title") or ""), float(c["start_time"]), float(c["end_time"])) for c in chs]
            segs = [s for s in segs if s[1]]
            if not segs:
                lf = hints.get(vid)
                if not lf or lf in ("chapters", "channel"): st["no_leaf"] += 1; print("no leaf:", vid, d.get("title")); continue
                segs = [(d.get("title") or "", lf, a.edge_s if dur > 3 * a.edge_s else 0.0, dur - a.edge_s if dur > 3 * a.edge_s else dur)]
            for title, lf, s, e in segs:
                t = s
                while e - t >= 6:
                    t1 = min(e, t + a.chunk_s)
                    if e - t1 < 6: t1 = e
                    fh.write(json.dumps({"uid": f"yt:{vid}", "rec": f"yt:{vid}", "path": str(audio.resolve()), "leaf": lf,
                                         "start_s": round(t, 2), "end_s": round(t1, 2), "title": title, "video_title": d.get("title"),
                                         "licence": "creator, consented", "src": "yt-consented", "author": chan, "group": vid,
                                         "url": f"https://www.youtube.com/watch?v={vid}&t={int(t)}s"}) + "\n")
                    n += 1; st[lf] += 1; t = t1
    print(n, "sources", dict(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
