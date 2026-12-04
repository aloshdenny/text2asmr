#!/usr/bin/env python3
"""Stems phase 2: check with Gemini (Vertex AI) that each new stem window really is its leaf; drop the failures.

Gemini is not told the intended leaf. It hears the window and lists every audible sound from the gold-2 menu (the
menu Alosh labels with), plus the one main sound. A window passes when:
  - the intended leaf is among the sounds it lists,
  - the main sound is the intended leaf, or another leaf of the same 20-label class (then the stem takes that leaf),
    except for "something else" leaves, where the main sound must be the leaf itself,
  - it hears no voice (speech, whispering, singing, humming, laughing) and no music,
  - every other sound is room tone or white noise (moaning may also carry breathing).
So a passing stem gives the mixer one clean label. Phase 3 (reassign, the default): a window whose intended leaf is not
heard passes as the leaf Gemini does hear when that main sound is a menu leaf and every other sound is in its class or
room tone (reason "reassigned:<intended>-><final>"), and the main sound is one of the targeted leaves (REASSIGN_TO); phase 2 dropped these. `--rejudge old.jsonl` re-applies the rule to
results already in a check file without calling Gemini. Windows with leaf "*" (speech gaps mined from creators' roleplays) take
Gemini's main sound as their leaf when it is one of OPEN_LEAVES, under the same rules.

  python stem_gemini_check.py windows.jsonl [more.jsonl ...] --out gemini_check.jsonl --threads 32
Env: MODEL (default gemini-3.1-pro-preview), THINK (default LOW), FALLBACK (a model a call switches to after 4 429s). Bearer token from `gcloud auth print-access-token`,
refreshed every 40 minutes and on a 401 (falls back to
application-default credentials when the user login needs an interactive re-auth). Resumable: windows already in --out with a result are skipped.
"""
from __future__ import annotations
import argparse, base64, json, os, subprocess, threading, time, urllib.error, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve()
GOLD = next((p for p in [Path(os.environ.get("GOLD_MENU", "/nonexistent"))] + [d / "data" / "gold" / "asmr_gold_2.leaves.json" for d in _HERE.parents]
             if p.exists()), None)   # the gold-2 menu; data/ is not in worktrees, so look up the tree (or set GOLD_MENU)
VX = "https://aiplatform.googleapis.com/v1/projects/superfloat-t2a/locations/global/publishers/google/models/"
SAFE = [{"category": c, "threshold": "BLOCK_NONE"} for c in
        ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")]
VOICE = {"whispering", "soft_speech", "normal_speech", "humming", "singing_soft", "laughing", "background_music"}
ROOM = {"silence", "white_noise"}
BREATH = {"breathing", "heavy_breathing", "sighing"}
OPEN_LEAVES = {"kissing", "lip_smacking", "tongue_clicking", "wet_mouth", "licking_sucking", "moaning", "gagging_oral_sex",
               "sex_slapping_intercourse", "wet_sounds_fingering_stroking", "vibrator", "mic_touching", "mic_brushing",
               "mic_scratching", "mic_cover", "finger_flicking_snapping", "comb_card_riffling", "nail_tapping"}


def load_menu():
    L = json.loads(GOLD.read_text())
    leaf_of = {l["label"]: l["leaf"] for l in L if l["leaf"] != "other"}
    legacy = {l["leaf"]: l["legacy"] for l in L}
    groups: dict[str, list[str]] = {}
    for l in L:
        if l["leaf"] != "other": groups.setdefault(l["group"], []).append(l["label"])
    menu = "\n".join(f"{g}: " + "; ".join(n) for g, n in groups.items())
    return leaf_of, legacy, menu


LEAF_OF, LEGACY, MENU = load_menu()
NAMES = list(LEAF_OF) + ["something else"]
PROMPT = f"""You are checking a short clip for a sound-event dataset of ASMR trigger sounds.
Listen to the whole clip carefully, including quiet sounds.
1. "sounds": list every sound from the menu below that is clearly audible at any point. Only name sounds you actually hear;
   do not guess from context. Use the closest menu item. Distinguish sounds made on or against the microphone itself
   (microphone touching / brushing / scratching / mic cover) from sounds made by objects near it. Include any voice
   (speech, whispering, humming, singing, laughing) and any music, however quiet. If an audible sound fits nothing on the
   menu, include "something else".
2. "main": the one sound that is most prominent for most of the clip.

Menu (group: items):
{MENU}
something else"""
SCHEMA = {"type": "OBJECT", "properties": {"sounds": {"type": "ARRAY", "items": {"type": "STRING", "enum": NAMES}},
                                           "main": {"type": "STRING", "enum": NAMES}}, "required": ["sounds", "main"]}


class Vertex:
    def __init__(self, model: str, think: str | None):
        self.model, self.think, self.lock, self.tok, self.at = model, think, threading.Lock(), None, 0.0
        self.fallback = os.environ.get("FALLBACK", "")
        self.stats = Counter()

    def token(self, force=False):
        with self.lock:
            if force or not self.tok or time.time() - self.at > 40 * 60:
                for cmd in (["gcloud", "auth", "print-access-token"], ["gcloud", "auth", "application-default", "print-access-token"]):
                    self.tok = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
                    if self.tok: break     # the user login can need an interactive re-auth; application-default creds still refresh
                self.at = time.time()
            return self.tok

    def call(self, path: str) -> dict:
        body = {"contents": [{"role": "user", "parts": [
                    {"inline_data": {"mime_type": "audio/mp3", "data": base64.b64encode(Path(path).read_bytes()).decode()}},
                    {"text": PROMPT}]}],
                "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0},
                "safetySettings": SAFE}
        if self.think: body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.think}
        err = None; model = self.model; n429 = 0
        for t in range(10):
            req = urllib.request.Request(VX + f"{model}:generateContent", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + self.token()})
            try:
                d = json.load(urllib.request.urlopen(req, timeout=240))
                c = (d.get("candidates") or [{}])[0]
                txt = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []))
                if not txt:       # empty reply: retry a few times, then give up as an error
                    self.stats["empty"] += 1; err = str(c.get("finishReason") or d.get("promptFeedback")); time.sleep(2); continue
                j = json.loads(txt)
                return {"sounds": j.get("sounds", []), "main": j.get("main"), "tokens": d.get("usageMetadata", {}).get("totalTokenCount"),
                        "model_used": model}
            except urllib.error.HTTPError as e:
                err = f"{e.code} {e.read().decode(errors='replace')[:200]}"
                self.stats[e.code] += 1
                if e.code == 401: self.token(force=True); continue
                if e.code == 429:
                    n429 += 1
                    if n429 >= 4 and self.fallback and model != self.fallback:    # hard 429: switch this call to the fallback
                        model = self.fallback; self.stats["fallback"] += 1; continue
                if e.code in (429, 500, 503, 504): time.sleep(min(60, 4 * 2 ** t)); continue
                return {"error": err}
            except Exception as e:
                err = f"{type(e).__name__} {e}"[:200]; self.stats["exc"] += 1; time.sleep(5)
        return {"error": err}


REASSIGNABLE = set(LEAF_OF.values()) - VOICE - ROOM - {"other"}
# Phase 3 re-assigns only into the targeted leaves (mic, mouth, sex and hand leaves): on phase 2's windows an open rule
# would also have moved ~800 windows into nature, crinkling, clicking, bubbling... (crinkling already fell in phase 2).
REASSIGN_TO = OPEN_LEAVES & REASSIGNABLE


def siblings(leaf: str) -> set[str]:
    lg = LEGACY.get(leaf)
    return {l for l, g in LEGACY.items() if g == lg} if lg != "something else" else {leaf}


def verdict(leaf: str, sounds_lbl: list[str], main_lbl: str | None, reassign: bool = True) -> tuple[bool, str, str]:
    """(pass, reason, final leaf). With reassign (phase 3), a window whose intended leaf is not heard (or is drowned by a
    sound of another class) passes as the leaf Gemini does hear, when that main sound is a menu leaf and every other sound
    is its own class or room tone; the reason is then "reassigned:<intended>-><final>"."""
    ok, why, final = _verdict(leaf, sounds_lbl, main_lbl)
    if ok or not reassign or why == "voice_or_music" or leaf == "*": return ok, why, final
    S = {LEAF_OF.get(s, "other") for s in sounds_lbl}; main = LEAF_OF.get(main_lbl or "", "other")
    if main not in REASSIGN_TO or main not in S or main == leaf or leaf in S: return ok, why, final
    if S - siblings(main) - ROOM - (BREATH if main == "moaning" else set()): return ok, why, final
    return True, f"reassigned:{leaf}->{main}", main


def _verdict(leaf: str, sounds_lbl: list[str], main_lbl: str | None) -> tuple[bool, str, str]:
    """Phase 2's rule: (pass, reason, final leaf)."""
    S = {LEAF_OF.get(s, "other") for s in sounds_lbl}; main = LEAF_OF.get(main_lbl or "", "other")
    if S & VOICE: return False, "voice_or_music", leaf
    if leaf == "*":       # mined speech gaps: Gemini names the leaf; only mouth, sex and mic leaves are wanted
        if main not in OPEN_LEAVES: return False, f"main_is_{main}", leaf
        leaf = main
    if leaf not in S: return False, "not_heard", leaf
    lg = LEGACY.get(leaf)
    same = {l for l, g in LEGACY.items() if g == lg} if lg != "something else" else {leaf}
    if main not in same: return False, f"main_is_{main}", leaf
    ok_extra = same | ROOM | (BREATH if leaf == "moaning" else set())
    extra = S - ok_extra
    if extra: return False, "other_sounds:" + ",".join(sorted(extra)), leaf
    return True, "ok", main if main in same and main in S else leaf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rejudge", action="store_true", help="manifests are earlier check files: re-apply the rule, no calls")
    a = ap.parse_args()
    if a.rejudge:
        st = Counter()
        with open(a.out, "w", encoding="utf-8") as fh:
            for m in a.manifests:
                for l in open(m, encoding="utf-8"):
                    r = json.loads(l)
                    if "sounds" in r:
                        ok, why, final = verdict(r["leaf"], r["sounds"], r.get("main"))
                        r.update({"pass_p2": r.get("pass"), "pass": ok, "reason": why, "final_leaf": final})
                        st["reassigned" if why.startswith("reassigned") else ("pass" if ok else "fail")] += 1
                    fh.write(json.dumps(r) + "\n")
        print("REJUDGED", dict(st)); return 0
    vx = Vertex(os.environ.get("MODEL", "gemini-3.1-pro-preview"), os.environ.get("THINK", "LOW") or None)
    rows = [json.loads(l) for m in a.manifests for l in open(m, encoding="utf-8")]
    done = set()
    if a.out.exists():
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l)
            if "sounds" in r: done.add((r["uid"], r["leaf"]))
    todo = [r for r in rows if (r["uid"], r["leaf"]) not in done]
    if a.limit: todo = todo[:a.limit]
    print(f"{len(rows)} windows, {len(todo)} to check with {vx.model}", flush=True)
    st = Counter(); t0 = time.time()

    def one(r):
        return r, vx.call(r["path"])
    with open(a.out, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.threads) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, r) for r in todo])):
            r, g = f.result()
            rec = {"uid": r["uid"], "leaf": r["leaf"], "src": r["src"], "model": vx.model, **g}
            if "sounds" in g:
                ok, why, final = verdict(r["leaf"], g["sounds"], g.get("main"))
                rec.update({"pass": ok, "reason": why, "final_leaf": final}); st["pass" if ok else "fail"] += 1
            else: st["error"] += 1
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if k % 100 == 0: print(f"{k}/{len(todo)} {time.time() - t0:.0f}s {dict(st)} http {dict(vx.stats)}", flush=True)
    print("CHECK_DONE", dict(st), dict(vx.stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
