#!/usr/bin/env python3
"""The two T2A v2 failure modes, counted on ab_decoder_v2.py results (faster-whisper medium.en transcripts):

  * last word wrong: the line's last word is not among the transcript's last two words, cut ("roo-") or misheard (v2's short lines "clip last
    words")
  * stray interjections: "oh", "hm", "mm", "ah", "uh", "huh", "eh" (any spelling length) in the transcript that the
    script does not have, counted per take, and separately for lines that carry a [breathing] tag (v2-full said "oh" /
    "hm?" on breathing tags)

  python score_v9_checks.py --lines ab_lines.jsonl long_lines.jsonl --results v1=ab_decoder/results.jsonl@base v9=...
`@flow` picks one decoder from a results file that has several (ab_decoder's v1 run has base and v2).
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path

INTERJ = re.compile(r"^(o+h+|h+m+|m{2,}|a+h+|u+h+|hu+h+|e+h+)$")
words = lambda s: re.findall(r"[a-z']+", re.sub(r"\[[^\]]*\]", " ", s.lower()))

ap = argparse.ArgumentParser()
ap.add_argument("--lines", type=Path, nargs="+", required=True)
ap.add_argument("--results", nargs="+", required=True, help="name=results.jsonl[@flow]")
ap.add_argument("--json", type=Path)
a = ap.parse_args()
text = {}
for f in a.lines:
    for l in f.read_text().splitlines():
        if l.strip(): r = json.loads(l); text[r["id"]] = r["text"]
out = {}
for spec in a.results:
    name, path = spec.split("=", 1)
    path, flow = (path.split("@") + [None])[:2]
    rs = [json.loads(l) for l in open(path) if l.strip()]
    rs = [r for r in rs if flow is None or r.get("flow") == flow]
    agg = defaultdict(list)
    for r in rs:
        ref = text[r["id"]]; rw, hw = words(ref), words(r["hyp"])
        stray = sum(1 for w in hw if INTERJ.match(w)) - sum(1 for w in rw if INTERJ.match(w))
        agg["wer"].append(r["wer"]); agg["stray"].append(max(0, stray))
        agg["last_wrong"].append(bool(rw) and rw[-1] not in hw[-2:])
        if "[breathing]" in ref: agg["stray_breath"].append(max(0, stray))
        if r.get("whisper_line"): agg["voiced_whisper"].append(r["voiced_frac"])
        agg["spk"].append(r["spk_sim"])
    m = lambda k: round(sum(agg[k]) / len(agg[k]), 3) if agg[k] else None
    out[name] = {"takes": len(rs), "wer": m("wer"), "last_word_wrong": m("last_wrong"), "stray_per_take": m("stray"),
                 "stray_per_breathing_take": m("stray_breath"), "whisper_voiced_frac": m("voiced_whisper"), "spk_sim": m("spk")}
    print(name, json.dumps(out[name]))
if a.json: a.json.write_text(json.dumps(out, indent=1))
