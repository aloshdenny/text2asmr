"""One text screen for every entry point of the dataset (DATASET_PLAN.md §6.1).

Layer 1 is the project's own screens, imported unchanged: content_filter.blocked_title (titles) and
screen_transcripts.TERMS / AGES / PARENT_INCEST (spoken or written text), plus the research server's blocklists
(blocked_recordings.txt, transcript_screen_v3.jsonl). Layer 2 adds the stated-age forms those miss ("ten years old",
"16yo", "15 y/o", "10th grade", "I'm 16"). Anything that hits either layer is blocked: the record is never written.
A semantic (LLM) minor-coded classifier is planned but not run here; records say screens.semantic = "not_run".

Register (sfw / nsfw) is a separate, conservative call: explicit-term lexicon + nsfw_hint tags + the source's own
register. It decides the label, never whether an example is allowed.
"""
from __future__ import annotations

import re
from functools import lru_cache

from common import DATA, read_jsonl

from content_filter import blocked_title  # noqa: E402  (project script, unchanged)
from screen_transcripts import AGES, PARENT_INCEST, TERMS  # noqa: E402

SCREENS_VERSION = "screens-2026-11-11"

_UNDER = r"(?:1[0-7]|[1-9])"
_WORD_UNDER = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)"
EXTRA_AGES = re.compile(
    rf"\b{_WORD_UNDER}[ -]years?[ -]old\b"                                   # "ten years old" (AGES starts at eleven)
    rf"|\b{_UNDER} ?(?:yo|y/o|y\.o\.?|yrs? old)\b"                           # "16yo", "15 y/o"
    rf"|\b(?:[1-9]|1[0-2])(?:st|nd|rd|th) grade\b|\bgrade (?:school|[1-9]|1[0-2])\b"
    # "I'm 16" / "she's only fifteen": 10-17 only ("you're one of a kind", "I'm 5 minutes away" are not ages)
    r"|\b(?:i'?m|i am|she'?s|she is|he'?s|he is|you'?re|you are|they'?re|turned|turning) (?:only |just |barely )?"
    r"(?:1[0-7]|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)\b"
    r"(?![ -]?(?:minutes?|mins?|hours?|days?|weeks?|months?|times|percent|%|dollars|bucks|inches|feet|o'clock|of|more|"
    r"seconds?|steps?|feet|pounds|miles|k\b))"
)

# Register only (never a block). Strong = unambiguously sexual in these scripts; weak = sexual in context but also
# anatomical, historical or everyday ("naked", "penis", "moan", "sex"). Profanity ("fuck") is not a register signal:
# measured on the 398 YouTube SFW transcripts it fired 195 times, almost all swearing (2026-11-11).
EXPLICIT = re.compile(
    r"\b(?:cock|cocks|pussy|pussies|cum|cumming|clit|clitoris|orgasm\w*|tits|boobs|blowjob\w*|handjob\w*|"
    r"deepthroat\w*|creampie\w*|horny|masturbat\w*|jerk(?:ing)? off|nsfw|lewd|slut\w*|whore\w*|cocksuck\w*|"
    r"erection|cunt|dildo\w*|vibrator|bdsm|fingering|grind(?:ing)? on)\b",
    re.I,
)
WEAK_EXPLICIT = re.compile(
    r"\b(?:sex|sexy|sexual\w*|naked|nude|penis|vagina|anal|nipples?|moan(?:ing|s|ed)?|thrust\w*|spank\w*|"
    r"kinky|edging|dick|dicks|aroused|arousal|breasts?|undress\w*|lick(?:ing)? (?:you|your|my)|suck(?:ing)? (?:on|your|my))\b",
    re.I,
)
PROFANITY = re.compile(r"\b(?:fuck\w*|shit\w*|bitch\w*|damn|asshole)\b", re.I)
STOP = set("the a an and or but to of in on at for with you i me my your it is are was be this that we they he she "
           "not do so just like what no yes oh okay ok can will have here there now".split())


@lru_cache(maxsize=1)
def blocklists() -> tuple[frozenset, frozenset]:
    """(blocked recordings incl. 'yt:<id>', recordings blocked by the transcript screen)."""
    recs = {l.strip() for l in open(DATA / "screens" / "blocked_recordings.txt", encoding="utf-8") if l.strip()}
    tx = {r["rec"] for r in read_jsonl(DATA / "screens" / "transcript_screen_v3.jsonl") if r.get("blocked")}
    return frozenset(recs), frozenset(tx)


def recording_blocked(rec: str) -> str | None:
    """Reason a source recording is on the project's blocklists, else None. rec = '<creator>/<file>' or 'yt:<id>'."""
    recs, tx = blocklists()
    if rec in recs:
        return "blocklist:blocked_recordings"
    if rec in tx:
        return "blocklist:transcript_screen_v3"
    return None


def screen_title(title: str) -> dict:
    return {"title": "block" if blocked_title(title.replace("/", " ")) else "pass"}


def screen_text(text: str) -> dict:
    """Layer 1 + 2 on any text (prompt, script, caller turn, ASR). Returns per-screen 'pass' / 'block'."""
    t = " ".join(text.lower().split())
    return {
        "terms": "block" if TERMS.search(t) else "pass",
        "ages": "block" if AGES.search(t) else "pass",
        "parent_incest": "block" if PARENT_INCEST.search(t) else "pass",
        "ages_extra": "block" if EXTRA_AGES.search(t) else "pass",
    }


def english_ok(text: str, min_words: int = 30) -> bool:
    """Crude English check (the regex screens are English-only, so non-English text is dropped, not trusted)."""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    allw = text.split()
    if len(allw) < min_words:
        return len(words) >= 0.8 * max(1, len(allw))
    return len(words) >= 0.8 * len(allw) and sum(w in STOP for w in words) >= 0.15 * len(words)


def explicit_hits(text: str) -> dict:
    return {"strong": len(EXPLICIT.findall(text)), "weak": len(WEAK_EXPLICIT.findall(text)),
            "profanity": len(PROFANITY.findall(text))}


def passed(screens: dict) -> bool:
    return all(v in ("pass", "not_run") for v in screens.values())
