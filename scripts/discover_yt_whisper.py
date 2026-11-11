#!/usr/bin/env python3
"""Find whispered-speech ASMR videos on YouTube for a whisper T3 adapter (T2A whisper, 2026-11-10).

The T2A v2 data are creator recordings in which whispering and soft speaking mix: a "whisper" reference picked from
them was 41% voiced and the v2-edges render of it 56% (Alosh heard it as spoken voice). Videos whose titles say the
whole thing is whispered are the cleaner source. Per query, one flat yt-dlp search (metadata only, no download); a
video is a candidate when its title says whisper(ing/ed), does not say it mixes in other speech or has none to
transcribe (soft spoken, no talking, inaudible, unintelligible, mouth sounds), is 8-120 min long, and passes the
content filter (content_filter.blocked_title: minor-coded titles). At most --per-channel videos per channel, so
many voices are heard. Each candidate is checked by ear-proxy later: download_yt_whisper.py measures how voiced it
really is before anything is transcribed.

  python discover_yt_whisper.py --out ~/t2a_local/whisper/candidates.jsonl --per-query 60
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from content_filter import blocked_title

QUERIES = [
    "whisper asmr", "asmr whispering", "asmr whispered", "asmr close up whispering", "asmr ear to ear whispering",
    "asmr whispering you to sleep", "asmr whispered reading", "asmr whispered story", "asmr whisper ramble",
    "asmr whispered rambling", "asmr whisper role play", "asmr whispering positive affirmations",
    "asmr whispered bedtime story", "asmr whispering trigger words", "asmr whispered book reading",
    "asmr whisper chat", "asmr whispered guided meditation", "asmr whispering in your ear",
    "asmr boyfriend whisper", "asmr girlfriend whispering", "asmr male whisper", "asmr deep voice whisper",
    "asmr whispered compliments", "asmr whispered poetry", "asmr whispering wikipedia",
    "asmr whispered history", "asmr whisper q&a", "asmr whispered facts", "asmr whispered tarot",
    "asmr whispering spa roleplay", "asmr whispered doctor roleplay", "asmr whispered haircut roleplay",
]
MORE = [   # second pass (2026-11-11): deeper searches and themes the first list missed
    "whispered asmr for sleep", "asmr whisper only", "asmr whispering only no music", "asmr inaudible free whisper",
    "asmr whispered storytime", "asmr whispered life update", "asmr whisper get ready with me", "asmr whispered makeup tutorial",
    "asmr whispered unboxing", "asmr whispered show and tell", "asmr whispered collection", "asmr whispered review",
    "asmr whispered news", "asmr whispered recipe", "asmr whispered travel", "asmr whispered gaming",
    "asmr whispered lecture", "asmr whispered science", "asmr whispered space facts", "asmr whispered animal facts",
    "asmr whispered geography", "asmr whispered language lesson", "asmr whispered spelling your name",
    "asmr whispered counting", "asmr whispered countdown to sleep", "asmr whispered sleep hypnosis",
    "asmr whispered sleep story for adults", "asmr whispered fairy tale", "asmr whispered classic literature",
    "asmr whispered bible reading", "asmr whispered quran recitation", "asmr whispered journal reading",
    "asmr whispered letter reading", "asmr whispered dictionary", "asmr whispered menu reading",
    "asmr whispered catalog", "asmr whispered magazine", "asmr whispered page turning reading",
    "asmr whispered interview", "asmr whispered podcast", "asmr whispered ramble about life",
    "asmr whispered tea and chat", "asmr whispered friend roleplay", "asmr whispered library roleplay",
    "asmr whispered shop roleplay", "asmr whispered hotel roleplay", "asmr whispered eye exam",
    "asmr whispered cranial nerve exam", "asmr whispered personal attention", "asmr whisper scottish",
    "asmr whisper irish accent", "asmr whisper british accent", "asmr whisper australian accent",
    "asmr whisper southern accent", "asmr whisper french accent english", "asmr whispered german accent english",
    "asmr whisper indian accent", "asmr whispering mic brushing talking", "binaural whisper asmr",
    "asmr whispered 3dio", "asmr whisper blue yeti", "asmr whisper old video", "asmr whisper 2016",
    "asmr whisper 2018", "asmr whisper 2020", "asmr whisper 2023", "asmr whisper 2025",
]
WHISPER = re.compile(r"whisper", re.I)
MIXED = re.compile(r"soft[\s-]*spok|no[\s-]*talk|inaudible|unintelligible|mouth sounds?|tingle immunity|fast", re.I)


def search(q: str, n: int, ytdlp: str) -> list[dict]:
    out = subprocess.run([ytdlp, "--flat-playlist", "-J", "--no-warnings", f"ytsearch{n}:{q}"],
                         capture_output=True, text=True, timeout=300)
    if out.returncode != 0: print(f"  {q}: {out.stderr.strip()[:200]}", flush=True); return []
    return json.loads(out.stdout).get("entries") or []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-query", type=int, default=60)
    ap.add_argument("--per-channel", type=int, default=3)
    ap.add_argument("--min-min", type=float, default=8.0)
    ap.add_argument("--max-min", type=float, default=120.0)
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between searches")
    ap.add_argument("--ytdlp", default="/opt/homebrew/bin/yt-dlp")
    ap.add_argument("--more", action="store_true", help="search MORE after QUERIES (the first list is then mostly 'seen')")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(l)["id"]: json.loads(l) for l in a.out.open()} if a.out.exists() else {}
    per_ch = Counter(r["channel"] for r in have.values())
    why = Counter()
    for q in QUERIES + (MORE if a.more else []):
        for e in search(q, a.per_query, a.ytdlp):
            vid, title, ch = e.get("id"), e.get("title") or "", e.get("channel") or e.get("uploader") or "?"
            dur = (e.get("duration") or 0) / 60
            if not vid or vid in have: why["seen"] += 1; continue
            if not WHISPER.search(title): why["title not whisper"] += 1; continue
            if MIXED.search(title): why["mixed / no speech"] += 1; continue
            if not a.min_min <= dur <= a.max_min: why["length"] += 1; continue
            if blocked_title(title): why["content filter"] += 1; continue
            if per_ch[ch] >= a.per_channel: why["channel cap"] += 1; continue
            have[vid] = {"id": vid, "title": title, "channel": ch, "channel_id": e.get("channel_id"), "min": round(dur, 1), "query": q}
            per_ch[ch] += 1
            with a.out.open("a") as fh: fh.write(json.dumps(have[vid]) + "\n")
        print(f"{q}: {len(have)} candidates, {sum(r['min'] for r in have.values()) / 60:.0f} h, {len(per_ch)} channels | {dict(why)}", flush=True)
        time.sleep(a.pause)
    print("DISCOVER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
