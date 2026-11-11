#!/usr/bin/env python3
"""Check every record against the schema rules of DATASET_PLAN.md §4 and write a summary.

Hard rules (a failure is an error): required fields present; register in {sfw, nsfw}; licence.commercial_ok set;
every screen 'pass' (or 'not_run' for the semantic layer); every model window parses with the renderer's regex,
uses only T3's trained tags and stays within 20 s / 55 words; an sfw record carries no nsfw-hint tag; prompts name
the record's register; splits are by group (no group in two splits).
Also re-screens every text field from scratch (a builder bug cannot let a blocked text through).

  python validate.py ../out/pilot/*.jsonl --summary ../out/pilot/SUMMARY.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_jsonl  # noqa: E402
import screens  # noqa: E402
import tags  # noqa: E402

REQ = ["id", "schema", "mode", "register", "lang", "input", "response", "provenance", "licence", "screens", "split"]


def check(r: dict) -> list[str]:
    errs = [f"missing {k}" for k in REQ if k not in r]
    if errs:
        return errs
    if r["register"] not in ("sfw", "nsfw"):
        errs.append("bad register")
    if "commercial_ok" not in r["licence"]:
        errs.append("licence.commercial_ok missing")
    bad = [k for k, v in r["screens"].items() if k != "version" and v not in ("pass", "not_run")]
    if bad:
        errs.append("screen not pass: " + ",".join(bad))
    for w in r["response"].get("model_windows", []):
        if not tags.model_text_ok(w["text"]):
            errs.append("model text tag: " + w["text"][:60]); break
        if w["end"] - w["start"] > tags.MAX_WIN_S + 1e-6 or len([t for t in w["text"].split() if not t.startswith("[")
                                                                and not t.endswith("s]")]) > tags.MAX_WIN_WORDS:
            errs.append("window too long"); break
    if not r["response"]["script"].startswith(f"#t2a v=1 mode={r['mode']} register={r['register']}"):
        errs.append("script header mismatch")
    if r["register"] == "sfw" and tags.nsfw_tags(r["response"].get("events", [])):
        errs.append("sfw record has nsfw tags")
    # independent re-screen of every text the record carries
    words = r["response"].get("words") or []
    if words:
        texts = [" ".join(w[0] for w in words)]
    else:   # --no-embed-words: re-screen the script body with tags and markers removed
        body = r["response"]["script"].split("\n", 1)[-1]
        texts = [re.sub(r"\[[^\]]*\]|<[^>]*>|^[AB]: ", " ", body, flags=re.M)]
    if r["mode"] == "story":
        texts += [p["text"] for p in r["input"]["prompts"]]
        if screens.screen_title(r["input"]["title"])["title"] == "block":
            errs.append("rescreen: title")
        if any(r["register"] not in p["text"].lower() for p in r["input"]["prompts"]):
            errs.append("prompt does not name register")
    else:
        texts.append(" ".join(w[0] for w in r["input"].get("caller_words", [])))
    for t in texts:
        s = screens.screen_text(t)
        if any(v == "block" for v in s.values()):
            errs.append("rescreen: " + ",".join(k for k, v in s.items() if v == "block")); break
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args()
    tot, errs = Counter(), Counter()
    groups: dict[str, set] = defaultdict(set)
    per = defaultdict(lambda: defaultdict(list))
    tagc = Counter()
    for f in a.files:
        for r in read_jsonl(f):
            key = f"{r['mode']}/{f.stem}/{r['register']}"
            tot[key] += 1
            for e in check(r):
                errs[e.split(":")[0]] += 1
            g = r["provenance"].get("creator") or r["provenance"].get("item", "").split("_I")[0]
            groups[g].add(r["split"])
            q = r["response"]
            per[key]["speech_min"].append(q.get("speech_s", 0) / 60 if "speech_s" in q else
                                          sum(w[1][1] - w[1][0] for w in (q.get("words") or [])) / 60)
            per[key]["windows"].append(len(q.get("model_windows", [])))
            per[key]["events"].append(len(q.get("events", [])))
            per[key]["split_" + r["split"]].append(1)
            for e in q.get("events", []):
                tagc[e["label"]] += 1
    leak = sum(1 for s in groups.values() if len(s) > 1)
    summary = {"records": dict(tot), "errors": dict(errs), "groups_in_two_splits": leak, "by_file": {}}
    for k, v in per.items():
        summary["by_file"][k] = {
            "records": tot[k], "speech_h": round(sum(v["speech_min"]) / 60, 2),
            "median_speech_min": round(statistics.median(v["speech_min"]), 1) if v["speech_min"] else 0,
            "model_windows": sum(v["windows"]), "events": sum(v["events"]),
            "splits": {s[6:]: len(x) for s, x in v.items() if s.startswith("split_")},
        }
    summary["top_event_labels"] = tagc.most_common(25)
    print(json.dumps(summary, indent=1))
    if a.summary:
        a.summary.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 1 if errs or leak else 0


if __name__ == "__main__":
    raise SystemExit(main())
