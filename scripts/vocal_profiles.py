#!/usr/bin/env python3
"""Per-creator vocal profiles from vocal_map rows: how often each creator laughs, giggles, moans, screams, breathes...
(events per hour, seconds per hour), how loud those sounds are next to their talking voice, and their pitch range.

  python vocal_profiles.py --rows a.jsonl b.jsonl --out profiles.jsonl --xlsx vocal_profiles.xlsx

Creator = first path component (soundgasm uploader). Rows with an "error" are skipped. Speech / Whispering are voice
modes, not events: they go into speech_share / whisper_share instead of the event table."""
from __future__ import annotations
import argparse, json
from collections import defaultdict
import numpy as np

MODES = {"Speech", "Whispering"}
# grouped so the sheet stays readable; raw AudioSet classes stay in the jsonl
GROUP = {"Laughter": "laugh", "Giggle": "giggle", "Snicker": "giggle", "Belly laugh": "laugh", "Chuckle, chortle": "chuckle",
         "Crying, sobbing": "crying", "Whimper": "whimper", "Wail, moan": "moan", "Groan": "groan", "Grunt": "grunt",
         "Sigh": "sigh", "Humming": "hum", "Breathing": "breath", "Pant": "pant", "Gasp": "gasp", "Wheeze": "breath",
         "Snoring": "snore", "Snort": "snort", "Cough": "cough", "Throat clearing": "throat", "Sneeze": "sneeze", "Sniff": "sniff",
         "Hiccup": "hiccup", "Burping, eructation": "burp", "Gargling": "mouth", "Chewing, mastication": "mouth", "Biting": "mouth",
         "Lip smacking": "mouth", "Shout": "shout", "Bellow": "shout", "Yell": "shout", "Whoop": "shout", "Battle cry": "shout",
         "Screaming": "scream", "Growling": "growl", "Roar": "roar", "Hiss": "hiss", "Purr": "purr", "Singing": "sing",
         "Yodeling": "sing", "Chant": "sing", "Whistling": "whistle"}
COLS = ["laugh", "giggle", "chuckle", "moan", "groan", "grunt", "whimper", "crying", "sigh", "breath", "pant", "gasp", "hum",
        "shout", "scream", "growl", "roar", "hiss", "purr", "mouth", "sniff", "cough", "throat", "sneeze", "snort", "snore",
        "hiccup", "burp", "sing", "whistle"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--xlsx"); ap.add_argument("--min-hours", type=float, default=0.5)
    a = ap.parse_args()
    seen, C = set(), defaultdict(lambda: {"recs": 0, "dur": 0.0, "speech": 0.0, "whisper": 0.0, "n": defaultdict(int),
                                           "sec": defaultdict(float), "peak_db": defaultdict(list), "f0": [], "loud": [], "repos": set(),
                                           "examples": defaultdict(list)})
    errors = 0
    for f in a.rows:
        for l in open(f):
            try: d = json.loads(l)
            except Exception: continue
            k = (d.get("repo"), d.get("path"))
            if k in seen: continue
            seen.add(k)
            if d.get("error") or not d.get("dur"): errors += 1; continue
            c = C[d["path"].split("/")[0]]; c["recs"] += 1; c["dur"] += d["dur"]; c["repos"].add(d["repo"])
            c["speech"] += d.get("speech_s", 0); c["whisper"] += d.get("whisper_s", 0)
            for e in d.get("events", []):
                if e["cls"] in MODES or e["cls"] not in GROUP: continue
                g = GROUP[e["cls"]]; c["n"][g] += 1; c["sec"][g] += e["end"] - e["start"]
                ex = c["examples"][g]
                if len(ex) < 5 or e["peak"] > ex[-1]["peak"]:   # keep the 5 most confident instances for listening checks
                    ex.append({"repo": d["repo"], "path": d["path"], "start": e["start"], "end": e["end"], "peak": e["peak"]})
                    ex.sort(key=lambda x: -x["peak"]); del ex[5:]
            for cls, db in (d.get("cls_peak_db") or {}).items():
                if cls in GROUP: c["peak_db"][GROUP[cls]].append(db)
            if d.get("f0_hz"): c["f0"].append((d["f0_hz"], d["dur"]))
            if d.get("loud_voice_db"): c["loud"].append((d["loud_voice_db"], d["dur"]))
    out = []
    for who, c in C.items():
        h = c["dur"] / 3600
        if h < a.min_hours: continue
        wavg = lambda xs, i: round(float(np.average([x[0][i] for x in xs], weights=[x[1] for x in xs])), 1) if xs else None
        talk_db = wavg(c["loud"], 2)
        p = {"creator": who, "repo": "/".join(sorted(c["repos"])), "recordings": c["recs"], "hours": round(h, 2),
             "speech_share": round(c["speech"] / c["dur"], 3), "whisper_share": round(c["whisper"] / c["dur"], 3),
             "f0_p5": wavg(c["f0"], 0), "f0_median": wavg(c["f0"], 2), "f0_p95": wavg(c["f0"], 4), "talk_db_median": talk_db,
             "per_hour": {g: round(c["n"][g] / h, 2) for g in COLS if c["n"][g]},
             "sec_per_hour": {g: round(c["sec"][g] / h, 1) for g in COLS if c["n"][g]},
             "count": {g: c["n"][g] for g in COLS if c["n"][g]},
             "peak_db_over_talk": {g: round(float(np.median(v)) - talk_db, 1) for g, v in c["peak_db"].items() if talk_db is not None and v},
             "examples": {g: v for g, v in c["examples"].items()}}
        out.append(p)
    out.sort(key=lambda p: -p["hours"])
    with open(a.out, "w") as fo:
        for p in out: fo.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(seen)} recordings, {errors} errors, {len(C)} creators, {len(out)} with >= {a.min_hours} h")
    if a.xlsx: write_xlsx(out, a.xlsx)


def write_xlsx(out, path):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = Workbook(); ws = wb.active; ws.title = "Per creator"
    head = ["Creator", "Recordings", "Hours", "Speech %", "Whisper %", "Pitch low (Hz)", "Pitch median (Hz)", "Pitch high (Hz)",
            "Talking loudness (dBFS)"] + [f"{g} /h" for g in COLS]
    ws.append(head)
    for p in out:
        ws.append([p["creator"], p["recordings"], p["hours"], round(100 * p["speech_share"]), round(100 * p["whisper_share"]),
                   p["f0_p5"], p["f0_median"], p["f0_p95"], p["talk_db_median"]] + [p["per_hour"].get(g) for g in COLS])
    for c in ws[1]: c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"; ws.column_dimensions["A"].width = 26
    for col in range(2, len(head) + 1): ws.column_dimensions[ws.cell(1, col).column_letter].width = 9
    ws2 = wb.create_sheet("Top creators per sound")
    ws2.append(["Sound", "Rank", "Creator", "Per hour", "Seconds per hour", "Total count", "Hours mapped", "Loudness vs talking (dB)"])
    for c in ws2[1]: c.font = Font(bold=True)
    for g in COLS:
        ranked = sorted([p for p in out if p["hours"] >= 1 and p["count"].get(g, 0) >= 5], key=lambda p: -p["per_hour"].get(g, 0))[:15]
        for i, p in enumerate(ranked, 1):
            ws2.append([g, i, p["creator"], p["per_hour"][g], p["sec_per_hour"][g], p["count"][g], p["hours"], p["peak_db_over_talk"].get(g)])
    ws2.column_dimensions["C"].width = 26
    ws3 = wb.create_sheet("Corpus totals")
    ws3.append(["Sound", "Events", "Creators with >= 5", "Hours of that sound"])
    for c in ws3[1]: c.font = Font(bold=True)
    for g in COLS:
        ws3.append([g, sum(p["count"].get(g, 0) for p in out), sum(1 for p in out if p["count"].get(g, 0) >= 5),
                    round(sum(p["sec_per_hour"].get(g, 0) * p["hours"] for p in out) / 3600, 2)])
    ws4 = wb.create_sheet("Notes")
    for line in ["Detector: PANNs Cnn14 (AudioSet) frame scores at 100/s, threshold 0.15, merged over 0.3 s gaps, min 0.15 s.",
                 "Counts are detector output, not hand labels: check a sample by ear before trusting a class.",
                 "Pitch: torchcrepe on voiced frames, duration-weighted percentiles 5/50/95 across the creator's recordings.",
                 "Loudness vs talking: median per-recording peak of that sound minus the creator's median talking loudness.",
                 "Creators with under 0.5 h mapped are left out."]:
        ws4.append([line])
    ws4.column_dimensions["A"].width = 120
    wb.save(path)


if __name__ == "__main__": main()
