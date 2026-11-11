#!/usr/bin/env python3
"""Call-mode text records from real two-person conversations (DATASET_PLAN.md §6.3, real-conversation track).

Source: Meta Seamless Interaction (CC-BY-NC 4.0) pairs in gs://superfloat-t2a-whisper/call/seamless/ (one word-timed
transcript + VAD per participant) and call/pilot_pairs.json (relationship per pair). Each pair gives two records, one
per direction: A = the companion (the side call_build_pilot.py re-voices), B = the caller (kept real).

Per conversation:
  IPUs       each speaker's words split at gaps >= 0.3 s
  backchannel  an IPU of <= 3 words, all from a backchannel lexicon ("mm", "yeah", "right", ...) that falls while the
             other speaker holds the floor (their speech within 1.5 s before and after) - written '<B: yeah>' inline
  turns      consecutive non-backchannel IPUs of one speaker; pauses inside a turn are '[pause N.Ns]'
  overlap    a turn starting before the other speaker's last IPU ended: '<overlap 0.42s>'; a gap: '<gap 0.80s>'
  nonverbal  VAD activity >= 0.3 s with no words (laughs, breaths, sighs the ASR skips): '<nonverbal 0.6s>', to be
             labelled from audio by the gap-tag pipeline (Gemini + CLAP), never guessed from text
Screens: the full text of *both* sides (the caller side is screened too). Register: sfw (lab conversations) unless
the explicit lexicon fires (then nsfw, conservatively).

  python build_call.py --out ../out/pilot/call_seamless.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, SCHEMA_VERSION, ontology, split_of, write_jsonl  # noqa: E402
import screens  # noqa: E402
import tags  # noqa: E402

IPU_GAP = 0.3
BC_WORDS = {"mm", "mhm", "mm-hmm", "mmhmm", "hmm", "uh-huh", "uhhuh", "yeah", "yea", "yes", "yep", "ya", "right",
            "okay", "ok", "oh", "wow", "really", "sure", "true", "totally", "exactly", "nice", "cool", "no", "nope",
            "ah", "aw", "aww", "huh", "gotcha", "definitely", "absolutely", "same", "damn", "god", "my", "oh my god"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def norm(w: str) -> str:
    return re.sub(r"[^a-z\-']", "", w.lower())


def load(pid: str):
    d = json.load(open(DATA / "gcs" / "seamless" / f"{pid}.json", encoding="utf-8"))
    words = [{"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
             for seg in d.get("metadata:transcript", []) for w in seg.get("words", [])
             if w.get("start") is not None and w.get("end") is not None and w.get("word")]
    words.sort(key=lambda w: w["start"])
    vad = [(float(v["start"]), float(v["end"])) for v in d.get("metadata:vad") or []]
    return words, vad


def ipus(words: list[dict], spk: str) -> list[dict]:
    out, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] >= IPU_GAP:
            out.append(cur); cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return [{"spk": spk, "start": u[0]["start"], "end": u[-1]["end"], "words": u} for u in out]


def nonverbal(vad, words, spk, min_s=0.3):
    """VAD stretches with no word inside them: candidate laughs / breaths / sighs."""
    out = []
    for s, e in vad:
        if e - s < min_s:
            continue
        if any(w["start"] < e and w["end"] > s for w in words):
            continue
        out.append({"spk": spk, "start": s, "end": e})
    return out


def is_bc(u, other: list[dict]) -> bool:
    toks = [norm(w["word"]) for w in u["words"]]
    if len(toks) > 3 or not toks or not all(t in BC_WORDS for t in toks):
        return False
    before = any(o["end"] >= u["start"] - 1.5 and o["start"] < u["start"] for o in other)
    after = any(o["start"] <= u["end"] + 1.5 and o["end"] > u["end"] for o in other)
    return before and after


def build_pair(pa: str, pb: str):
    """Script with A = pa (companion), B = pb (caller). Returns script body, stats, per-side words, A turns."""
    wa, va = load(pa)
    wb, vb = load(pb)
    ua, ub = ipus(wa, "A"), ipus(wb, "B")
    for u in ua:
        u["bc"] = is_bc(u, ub)
    for u in ub:
        u["bc"] = is_bc(u, ua)
    nv = nonverbal(va, wa, "A") + nonverbal(vb, wb, "B")
    allu = sorted(ua + ub, key=lambda u: u["start"])
    lines: list[str] = []
    turns: list[dict] = []
    st = Counter()
    offsets: list[float] = []
    last_end = {"A": None, "B": None}
    cur = None
    for u in allu:
        if u["bc"]:
            st[f"bc_{u['spk']}"] += 1
            if cur is not None and cur["spk"] != u["spk"]:
                cur["parts"].append(f"<{u['spk']}: " + " ".join(w["word"] for w in u["words"]) + ">")
            else:
                lines.append(f"<{u['spk']}: " + " ".join(w["word"] for w in u["words"]) + ">")
            last_end[u["spk"]] = u["end"]
            continue
        if cur is not None and cur["spk"] == u["spk"]:
            gap = u["start"] - cur["end"]
            if gap >= tags.MIN_GAP_S:
                cur["parts"].append(tags.pause_tag(gap))
            cur["parts"] += [w["word"] for w in u["words"]]
            cur["end"] = u["end"]; cur["words"] += u["words"]
            last_end[u["spk"]] = u["end"]
            continue
        if cur is not None:
            turns.append(cur)
            lines.append(f"{cur['spk']}: " + " ".join(cur["parts"]))
        other = "B" if u["spk"] == "A" else "A"
        prefix = []
        if last_end[other] is not None:
            off = u["start"] - last_end[other]
            offsets.append(off)
            if off < 0:
                prefix.append(f"<overlap {-off:.2f}s>"); st["overlaps"] += 1
            elif off >= 0.5:
                prefix.append(f"<gap {off:.2f}s>")
        cur = {"spk": u["spk"], "start": u["start"], "end": u["end"], "parts": prefix + [w["word"] for w in u["words"]],
               "words": list(u["words"])}
        st["turns"] += 1
        last_end[u["spk"]] = u["end"]
    if cur is not None:
        turns.append(cur)
        lines.append(f"{cur['spk']}: " + " ".join(cur["parts"]))
    # nonverbal markers go on their own line at their time, attributed to the speaker (script only)
    st["nonverbal_A"] = sum(1 for x in nv if x["spk"] == "A")
    st["nonverbal_B"] = sum(1 for x in nv if x["spk"] == "B")
    span = max([wa[-1]["end"] if wa else 0, wb[-1]["end"] if wb else 0]) - min(
        [wa[0]["start"] if wa else 0, wb[0]["start"] if wb else 0])
    turn_stats = {
        "span_s": round(span, 1), "turns": st["turns"], "overlaps": st["overlaps"],
        "backchannels_per_min_A": round(st["bc_A"] / max(span / 60, 1e-6), 2),
        "backchannels_per_min_B": round(st["bc_B"] / max(span / 60, 1e-6), 2),
        "floor_offset_median_s": round(statistics.median(offsets), 3) if offsets else None,
        "overlap_share_of_transfers": round(st["overlaps"] / max(len(offsets), 1), 3),
        "nonverbal_A": st["nonverbal_A"], "nonverbal_B": st["nonverbal_B"],
    }
    return "\n".join(lines), turn_stats, wa, wb, turns, nv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pairs = json.load(open(DATA / "gcs" / "pilot_pairs.json", encoding="utf-8"))["pairs"]
    have = {p.stem for p in (DATA / "gcs" / "seamless").glob("*.json")}
    c, rows = Counter(), []
    for pr in pairs:
        f1, f2 = pr["files"]
        if f1 not in have or f2 not in have:
            c["drop: transcript missing"] += 1; continue
        for comp, caller in ((f1, f2), (f2, f1)):
            body, ts, wa, wb, turns, nv = build_pair(comp, caller)
            if len(wa) < 20 or len(wb) < 20:
                c["drop: <20 words a side"] += 1; continue
            ta = " ".join(w["word"] for w in wa)
            tb = " ".join(w["word"] for w in wb)
            if not screens.english_ok(ta + " " + tb):
                c["drop: not english"] += 1; continue
            expl = screens.explicit_hits(ta + " " + tb)
            reg = "nsfw" if expl["strong"] >= 2 or 2 * expl["strong"] + expl["weak"] >= 8 else "sfw"
            scr = {}
            for side, txt in (("companion", ta), ("caller", tb)):
                for k, v in screens.screen_text(txt).items():
                    scr[f"{side}_{k}"] = v
            scr["semantic"] = "not_run"
            if not screens.passed(scr):
                c["drop: screen " + ",".join(k for k, v in scr.items() if v == "block")] += 1; continue
            scr["version"] = screens.SCREENS_VERSION
            # model windows for re-voicing the companion: one tags.build per A turn (no events: text only)
            wins = []
            for t in turns:
                if t["spk"] != "A":
                    continue
                _, w, _ = tags.build(t["words"], [])
                wins += w
            delivery = {"A": "soft", "B": "normal"}
            key = pr["key"]
            rows.append({
                "id": f"call-sm-{comp}", "schema": SCHEMA_VERSION, "mode": "call", "register": reg,
                "register_reason": f"Seamless lab conversation; explicit {expl}", "lang": "en",
                "input": {"caller_id": caller, "caller_words": [[w["word"], [round(w["start"], 3), round(w["end"], 3)]] for w in wb],
                          "caller_audio": f"gs://superfloat-t2a-whisper/call/seamless/{caller}.wav",
                          "caller_speaker": {"id": f"seamless:{caller}", "synthetic": False},
                          "caller_nonverbal": [[round(x["start"], 2), round(x["end"], 2)] for x in nv if x["spk"] == "B"]},
                "response": {"script": tags.header("call", reg, delivery) + "\n" + body,
                             "model_windows": wins,
                             "words": [[w["word"], [round(w["start"], 3), round(w["end"], 3)]] for w in wa],
                             "nonverbal": [[round(x["start"], 2), round(x["end"], 2)] for x in nv if x["spk"] == "A"],
                             "events": [],
                             "audio": f"gs://superfloat-t2a-whisper/call/pilot/wav/{key}.wav",
                             "audio_kind": "revoiced", "audio_status": "not_exported",
                             "original_audio": f"gs://superfloat-t2a-whisper/call/seamless/{comp}.wav",
                             "voice": {"id": "chatterbox_builtin", "synthetic": True,
                                       "ref": "Chatterbox default voice + aoxo/text2asmr-t2a-v2-edges (call_build_pilot.py)"}},
                "export": {"moshi_stereo": f"gs://superfloat-t2a-whisper/call/pilot/wav/{key}.wav",
                           "moshi_alignments": f"gs://superfloat-t2a-whisper/call/pilot/wav/{key}.json",
                           "layout": "left = companion (A), right = caller (B), 24 kHz"},
                "provenance": {"source": "facebook/seamless-interaction", "item": key, "relationship": pr.get("rel"),
                               "companion_participant": comp, "caller_participant": caller,
                               "transcript": "Seamless word timings", "derived_by": ["build_call.py"]},
                "licence": {"id": "CC-BY-NC-4.0", "commercial_ok": False,
                            "notes": "Meta Seamless Interaction; non-commercial; attribution required"},
                "screens": scr,
                "quality": {"turn_stats": ts, "windows": len(wins), "wer": None, "board_ab": None},
                "split": split_of(key.split("_I")[0]),
                "ontology": ontology()["version"], "tag_version": tags.TAG_VERSION if hasattr(tags, "TAG_VERSION") else 1,
            })
            c[f"keep {reg}"] += 1
    n = write_jsonl(a.out, rows)
    log(f"wrote {n} -> {a.out}; {dict(c)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
