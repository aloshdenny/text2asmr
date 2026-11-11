#!/usr/bin/env python3
"""Speech windows from the whispered YouTube videos (transcribe_yt_whisper.py), in clean_speech_v2.py's manifest
form (repo "local", source "<id>.m4a", creator = channel), packed exactly as build_speech_windows_v2.windows_for
packs the creator recordings: phrases joined with their real pauses as [pause Ns] tags, 2-20 s, looping text
dropped. There are no Qwen gap labels for these videos, so gaps are tagged by tag_yt_whisper_gaps.py (Gemini); untagged gaps are pause tags.

Whisper is unsure of whispers more often than of voice. A window is dropped when its words' mean probability is
under --min-p (Whisper's guess at a whispered word it barely heard is usually a plausible wrong word).

  python build_yt_whisper_windows.py --work ~/t2a_local/whisper --out ~/t2a_local/whisper/windows.jsonl
"""
from __future__ import annotations
import argparse, json, random, re, sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_speech_windows_v2 import dropped, windows_for
from content_filter import blocked_title


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-p", type=float, default=0.6)
    a = ap.parse_args()
    # gap tags (tag_yt_whisper_gaps.py): Gemini's vocal verdicts; a speech verdict counts only when context
    # re-transcription found words inside the gap (else Gemini heard breathy residue: the gap stays a pause)
    labels: dict = {}; st = Counter()
    words = {}                                               # verify_gap_words.py results, for --no-verify tagging
    if (a.work / "gap_words.jsonl").exists():
        words = {r["uid"]: r["inside"] for r in map(json.loads, (a.work / "gap_words.jsonl").open())}
    if (a.work / "gap_labels.jsonl").exists():
        for l in (a.work / "gap_labels.jsonl").open():
            r = json.loads(l); lab = r.get("label")
            if "inside" not in r and r["uid"] in words: r["inside"] = words[r["uid"]]
            if lab in ("whispering", "normal speech") and not r.get("inside"): lab = "other"; st["speech verdict, no words"] += 1
            if lab and lab != "other":
                src, ms = r["uid"].rsplit("_", 1); labels.setdefault(src, {})[int(ms)] = lab
    opt = SimpleNamespace(min_s=2.0, max_s=20.0, max_gap_s=6.0, prompt_s=4.0, max_words=55, max_repeat=3)
    rng = random.Random(0); rows = []
    meta = {}                                                 # screened.jsonl + screened_<machine>.jsonl from the other downloaders
    for f in sorted(a.work.glob("screened*.jsonl")):
        for l in f.open():
            if l.strip(): r = json.loads(l); meta[r["id"]] = r if r.get("keep") or r["id"] not in meta else meta[r["id"]]
    for f in sorted((a.work / "align").glob("*.json")):
        vid = f.stem; m = meta.get(vid)
        if not m or not m.get("keep"): continue
        if blocked_title(m["title"]): st["blocked title"] += 1; continue
        words = json.loads(f.read_text())
        creator = re.sub(r"[^A-Za-z0-9]+", "_", m["channel"]).strip("_") or vid
        for w in windows_for(f"{vid}.m4a", words, labels.get(f"{vid}.m4a", {}), opt, rng):
            ps = [x.get("p", 1.0) for x in words if w["start"] - 0.01 <= x["start"] and x["end"] <= w["end"] + 0.01]
            if not ps or sum(ps) / len(ps) < a.min_p: st["unsure words"] += 1; continue
            w.update(repo="local", creator=creator, title=m["title"]); rows.append(w); st["windows"] += 1; st["s"] += w["dur"]
        st["videos"] += 1
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{st['videos']} videos -> {st['windows']} windows, {st['s'] / 3600:.1f} h | {dict(st)} | dropped {dict(dropped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
