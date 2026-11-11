"""Story-mode prompts written *for* an existing performance, from its title (DATASET_PLAN.md §6.2, option a).

Deterministic: no LLM sees the title or the script, so this path works for NSFW recordings, which frontier LLM
policies bar from generation. Creator titles are hyphenated slugs ("M4F-You-Feel-Like-Home-SFW-Comfort-Being-Held-
Affirmations-Script-Fill"); YouTube titles are free text ("ASMR HAIRCUT ROLEPLAY | Scissors, Comb, ...").
Each recording gets 3 prompts in different user styles (short / medium / detailed), all naming the register.
"""
from __future__ import annotations

import random
import re

from common import stable_hash

VOICE = re.compile(r"(?<![a-z0-9])([fmnta]{1,3})4([fmnta]{1,3})(?![a-z0-9])", re.I)
WHO = {"f": "a woman", "m": "a man", "n": "a nonbinary speaker", "t": "a trans speaker", "a": "anyone"}
LISTENER = {"f": "a woman", "m": "a man", "n": "a nonbinary listener", "t": "a trans listener", "a": "any listener"}
META = re.compile(r"(?<![a-z])(?:script ?fill|scriptfill|sfw|nsfw|asmr|audio|binaural|3dio|re ?upload|reupload|"
                  r"repost|remaster(?:ed)?|patreon|preview|full|teaser|wip|ep(?:isode)?|part|pt|ch(?:apter)?|vol|"
                  r"no music|music|4k|hd|soundgasm|gwa|r ?18|18\+|f4m|m4f|f4f|m4m|f4a|m4a|a4a|ff4m|mm4f|f4mm|m4ff|"
                  r"\d+(?:st|nd|rd|th)?)(?![a-z])", re.I)
THEMES = [  # (pattern, phrase) - the phrase is how a user would ask for it
    (r"sleep|bedtime|insomnia|fall asleep|nap", "to help me fall asleep"),
    (r"comfort|hurt ?comfort|reassur|anxiety|panic|bad day|rough day|stress", "comforting me after a rough day"),
    (r"cuddl|held|holding|spoon", "with lots of cuddling"),
    (r"kiss", "with kisses"),
    (r"girlfriend|gf(?![a-z])", "as my girlfriend"),
    (r"boyfriend|bf(?![a-z])", "as my boyfriend"),
    (r"wife|husband|married|spouse", "as my spouse"),
    (r"roommate", "as my roommate"),
    (r"best ?friend|friends to lovers|friend", "as my close friend"),
    (r"stranger|meet ?cute|first date|date", "on a first date"),
    (r"confess|love ?confession|i love you|l ?bomb", "with a confession of love"),
    (r"praise|affirmation|good (girl|boy)", "full of praise and affirmations"),
    (r"tease|teasing|bratty|brat", "with playful teasing"),
    (r"yandere|obsess|possessive", "with a possessive yandere"),
    (r"monster|vampire|werewolf|demon|succubus|incubus|dragon|elf|alien|mermaid|siren|ghost", "with a fantasy creature"),
    (r"fantasy|medieval|knight|princess|prince|queen|king|witch|wizard|mage", "in a fantasy setting"),
    (r"sci ?fi|cyberpunk|android|robot|space", "in a sci-fi setting"),
    (r"rain|storm|thunder", "on a rainy night"),
    (r"fire ?place|cabin|winter|snow|cozy|cosy", "somewhere cozy"),
    (r"morning|wake ?up", "in the morning"),
    (r"care ?giver|caretak|sick|fever|nurse|doctor|medical|exam", "taking care of me"),
    (r"massage|spa|haircut|hair|brush", "with a relaxing personal-attention roleplay"),
    (r"breath|breathing|meditat|relax", "with slow breathing to relax"),
    (r"dom(?![a-z])|dominant|domme|sub(?![a-z])|submissive", "with a dominant/submissive dynamic"),
    (r"slow ?burn|romance|romantic|wholesome|sweet", "that's slow and romantic"),
    (r"angst|break ?up|jealous", "with some angst"),
]
SHORT = ["{who_short} {theme} story, {reg}", "{reg} asmr {theme_or_scene}", "{theme_or_scene}, {reg} please"]
MEDIUM = ["Can you do a {reg} ASMR story where {who} talks to {lis} {theme}? Scene: {scene}.",
          "I want a whispered {reg} roleplay: {scene}. Make it {theme_bare}.",
          "Tell me a {reg} story, {who} speaking to {lis}: {scene}."]
DETAILED = ["Write and perform a long, close-mic {reg} ASMR scene. Speaker: {who}. Listener: {lis_me}. "
            "Scenario: {scene}. Keep it intimate and slow, with real pauses and breaths{theme_tail}.",
            "Make it feel real: {who} talking softly to {lis} in a {reg} scene - {scene}. "
            "Take your time, whisper, let the pauses breathe{theme_tail}."]


def clean_slug(title: str) -> str:
    t = title.rsplit(".", 1)[0] if re.search(r"\.(m4a|mp3|ogg|wav)$", title, re.I) else title
    t = re.sub(r"[-_]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_title(title: str, kind: str = "creator") -> dict:
    raw = clean_slug(title) if kind == "creator" else title
    low = raw.lower()
    m = VOICE.search(low)
    speaker = listener = None
    if m:
        speaker = WHO.get(m.group(1)[0])
        listener = LISTENER.get(m.group(2)[0])
    # every theme word must start a word ("update" is not a date, "chair" is not hair, "space" is not a spa)
    themes = [phrase for pat, phrase in THEMES if re.search(r"(?<![a-z])(?:" + pat + r")", low)]
    if kind == "creator":
        scene = META.sub(" ", raw)
        scene = re.sub(r"\b(x listener|listener)\b", "you", scene, flags=re.I)
    else:
        scene = re.sub(r"(?i)\basmr\b|\(.*?\)|\[.*?\]|#\w+", " ", raw)
        scene = re.sub(r"[|•~]+", ",", scene)
    scene = re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", scene)).strip(" ,.-")
    sfw_flag = bool(re.search(r"(?<![a-z])sfw(?![a-z])", low)) and not re.search(r"(?<![a-z])nsfw(?![a-z])", low)
    return {"speaker": speaker, "listener": listener, "themes": themes, "scene": scene, "title_sfw": sfw_flag,
            "voice_code": m.group(0).upper() if m else None}


def make_prompts(title: str, register: str, kind: str = "creator", n: int = 3) -> list[dict]:
    p = parse_title(title, kind)
    rng = random.Random(stable_hash(title + register))
    who = p["speaker"] or "a soft-spoken voice"
    lis = p["listener"] or "me"
    theme = p["themes"][0] if p["themes"] else ""
    scene = p["scene"] or "a quiet, intimate moment"
    if len(scene) > 160:
        scene = scene[:160].rsplit(" ", 1)[0]
    fill = {
        "reg": register, "who": who, "lis": lis, "lis_me": f"me ({p['listener']})" if p["listener"] else "me", "scene": scene.lower() if scene.isupper() else scene,
        "who_short": (p["speaker"] or "").replace("a ", "", 1) or "whispered",
        "theme": theme or "cozy", "theme_bare": theme or "gentle and slow",
        "theme_or_scene": theme or scene, "theme_tail": (", " + ", ".join(p["themes"][:2])) if p["themes"] else "",
    }
    out = []
    for style, pool in (("short", SHORT), ("medium", MEDIUM), ("detailed", DETAILED))[:n]:
        tpl = rng.choice(pool)
        text = re.sub(r"\s+", " ", tpl.format(**fill)).strip()
        out.append({"style": style, "text": text})
    return out
