"""Tag grammar v1 (DATASET_PLAN.md §3): a script layer stored in the record and a model layer T3 can read.

Script layer:  '#t2a v=1 mode=story register=sfw delivery=whisper' header, words, '[leaf name]' / '[legacy label]'
               event tags, '[pause N.Ns]', and script-only markers in angle brackets ('<asr gap 2.1s>',
               '<long gap 14.0s>', call mode: 'A:' / 'B:' turns, '<B: mm-hm>', '<overlap 0.3s>').
Model layer:   exactly what build_speech_windows_v2.py trains T3 on today: words, [breathing] / [oral sounds] /
               [moaning], [pause N.Ns] (0.5 s steps, >= 0.5 s, gaps >= 0.7 s only), <= 20 s and <= 55 words a window,
               a gap > 6 s ends a window, a window over a speech-labelled gap (aligner missed words) is dropped.
"""
from __future__ import annotations

import re
from collections import Counter

from common import TAG_VERSION, leaf_legacy, leaf_nsfw

MIN_GAP_S = 0.7          # build_speech_windows_v2.py: only gaps this long are tagged
MAX_GAP_S = 6.0          # longer gaps end a window (trigger territory)
MAX_WIN_S = 20.0         # T3 v1 adapter: 510 speech tokens
MAX_WIN_WORDS = 55
MODEL_VOCAL = {"breathing": "breathing", "moaning": "moaning", "kissing": "oral sounds", "mouth sounds": "oral sounds",
               "licking": "oral sounds", "oral sounds": "oral sounds"}
SPEECHY = {"whispering", "normal speech", "soft_speech", "normal_speech"}
TAG_RE = re.compile(r"\[([a-z ]+?)(?: ([\d.]+)s)?\]")    # generate_t2a_v1.py's parser: model text must match it


def pause_tag(dur: float) -> str:
    return f"[pause {max(0.5, round(dur * 2) / 2):.1f}s]"


def header(mode: str, register: str, delivery: str | dict) -> str:
    if isinstance(delivery, dict):
        d = " ".join(f"delivery.{k}={v}" for k, v in delivery.items())
    else:
        d = f"delivery={delivery}"
    return f"#t2a v={TAG_VERSION} mode={mode} register={register} {d}"


def event_tag(ev: dict) -> str:
    return "[" + ev["label"].replace("_", " ") + "]"


def model_tag(ev: dict) -> str | None:
    """Roll a leaf / legacy label up to what the current T3 adapters were trained on, or None (becomes a pause)."""
    lab = ev["label"]
    legacy = leaf_legacy(lab) if ev.get("level") == "leaf" else lab
    if legacy in MODEL_VOCAL:
        return f"[{MODEL_VOCAL[legacy]}]"
    return None


def looped(text: str, max_repeat: int = 3) -> bool:
    """build_speech_windows_v2.looped: a word repeated more than max_repeat times in a row (tags ignored)."""
    toks = ["".join(ch for ch in t.lower() if ch.isalnum()) for t in text.split() if not t.startswith("[")]
    run = 1
    for x, y in zip(toks, toks[1:]):
        run = run + 1 if x and x == y else 1
        if run > max_repeat:
            return True
    return False


def gap_events(events: list[dict], g0: float, g1: float) -> list[dict]:
    """Events whose start falls inside the gap (same rule as build_speech_windows_v2.gap_tag, 50 ms slack).
    'silence' is not an event: the gap stays a pause."""
    return [e for e in events if g0 - 0.05 <= e["t"][0] < g1 and e["label"] != "silence"]


def build(words: list[dict], events: list[dict]) -> tuple[str, list[dict], Counter]:
    """words: [{'word','start','end'}] sorted; events: [{'label','level','t':[s,e],'tier','src'}].
    Returns (script body, model windows, stats)."""
    stats: Counter = Counter()
    words = [w for w in words if (w.get("word") or "").strip()]
    if not words:
        return "", [], stats
    parts: list[str] = [words[0]["word"].strip()]
    # model windows are cut with the same walk: a window holds (text parts, start, end, n words, ok)
    wins: list[dict] = []
    cur = {"parts": [words[0]["word"].strip()], "start": words[0]["start"], "end": words[0]["end"], "n": 1, "ok": True}

    def close():
        if cur["ok"] and cur["n"] and 0.5 <= cur["end"] - cur["start"] <= MAX_WIN_S and cur["n"] <= MAX_WIN_WORDS:
            text = " ".join(cur["parts"])
            if looped(text):
                stats["windows_looped"] += 1          # Whisper loops ("back, back, back"): never a target
                return
            wins.append({"start": round(cur["start"], 3), "end": round(cur["end"], 3), "text": text})
            stats["windows"] += 1
        else:
            stats["windows_dropped"] += 1

    for prev, w in zip(words, words[1:]):
        g0, g1 = float(prev["end"]), float(w["start"])
        gap = g1 - g0
        tok = w["word"].strip()
        script_bits: list[str] = []
        model_bit: str | None = None
        breaks = False
        if gap >= MIN_GAP_S:
            evs = gap_events(events, g0, g1)
            speechy = [e for e in evs if (e["label"] if e.get("level") != "leaf" else e["label"]) in SPEECHY]
            if speechy:
                script_bits.append(f"<asr gap {gap:.1f}s>")
                stats["asr_gaps"] += 1
                cur["ok"] = False                         # the transcript is incomplete here: no model window
            elif gap > MAX_GAP_S:
                tags = [event_tag(e) for e in evs]
                script_bits += tags + [f"<long gap {gap:.1f}s>"]
                breaks = True
            else:
                tags = [event_tag(e) for e in evs]
                mtags = [m for m in (model_tag(e) for e in evs) if m]
                script_bits += tags if tags else [pause_tag(gap)]
                if tags and not mtags:
                    script_bits.append(pause_tag(gap))     # a trigger fills the gap; T3 only hears the silence
                model_bit = Counter(mtags).most_common(1)[0][0] if mtags else pause_tag(gap)
                for t in tags:
                    stats["tag:" + t] += 1
        parts += script_bits + [tok]
        # model window walk
        if breaks or (w["end"] - cur["start"] > MAX_WIN_S) or cur["n"] + 1 > MAX_WIN_WORDS:
            close()
            cur.update(parts=[tok], start=w["start"], end=w["end"], n=1, ok=True)
            continue
        if model_bit:
            cur["parts"].append(model_bit)
        cur["parts"].append(tok)
        cur["end"] = w["end"]
        cur["n"] += 1
    close()
    return " ".join(parts), wins, stats


def nsfw_tags(events: list[dict]) -> list[str]:
    """Event labels that make an example NSFW-only: ontology nsfw_hint leaves and the legacy 'moaning'."""
    out = []
    for e in events:
        if e.get("level") == "leaf" and leaf_nsfw(e["label"]):
            out.append(e["label"])
        elif e.get("level") != "leaf" and e["label"] == "moaning":
            out.append(e["label"])
    return out


def model_text_ok(text: str) -> bool:
    """Every bracketed tag in model text must parse with the renderer's regex and be a known model tag."""
    for m in re.finditer(r"\[[^\]]*\]", text):
        if not TAG_RE.fullmatch(m.group(0)):
            return False
        name = TAG_RE.fullmatch(m.group(0)).group(1)
        if name not in ("pause", "breathing", "oral sounds", "moaning"):
            return False
    return True
