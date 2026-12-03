#!/usr/bin/env python3
"""Stems phase 2: Freesound pull for the thin leaves (mic, mouth and adult leaves), CC0 and CC-BY only, 1-600 s.

Each leaf has a few text queries. A sound is kept when:
  - its licence is CC0 or CC-BY (any version; the licence URL and the author are stored for credit),
  - its name, tags and description carry no minor-coded words (teen, high school, age play, parent-child ...),
  - it is not an external-check clip (gate_ext48 holds FSD50K clips, whose ids are Freesound ids) and not already a
    phase-1 stem,
  - for vibrator: no phone / notification words, because the query mostly returns phones buzzing.
The query is only a weak label. Every window cut from these files is checked by VAD and by Gemini afterwards.

The HQ mp3 preview is downloaded (all we keep; windows are cut and re-encoded downstream). Resumable via the manifest.

  FREESOUND_API_KEY=... python stem_freesound_p2.py --work <dir> --per-leaf 160 [--only kissing,mic_brushing]
"""
from __future__ import annotations
import argparse, json, os, re, time, urllib.parse, urllib.request, urllib.error
from collections import Counter
from pathlib import Path

QUERIES = {
    "mic_brushing":     ["mic brushing", "microphone brushing", "brushing microphone", "brush microphone asmr", "fluffy mic"],
    "mic_touching":     ["mic touching", "microphone handling", "mic handling noise", "touching microphone", "handling noise"],
    "mic_scratching":   ["mic scratching", "microphone scratching", "scratching microphone", "mic scratch"],
    "mic_cover":        ["mic cover", "microphone foam", "foam windscreen", "windscreen rubbing", "microphone cover"],
    "kissing":          ["kissing", "kisses", "kiss sound"],
    "wet_mouth":        ["mouth sounds", "wet mouth", "saliva", "mouth sounds asmr", "spit mouth"],
    "lip_smacking":     ["lip smack", "lips smacking", "lip smacking", "smacking lips"],
    "tongue_clicking":  ["tongue click", "tongue clicking", "clicking tongue", "tongue cluck"],
    "finger_flicking_snapping": ["finger flick", "finger snap", "snapping fingers", "finger snapping", "fingers snap"],
    "comb_card_riffling": ["comb riffle", "comb teeth", "card riffle", "card shuffle", "shuffling cards", "riffle"],
    "nail_tapping":     ["nail tapping", "fingernail tapping", "nails tapping", "tapping nails", "fingernails"],
    "moaning":          ["moan", "moaning", "female moan", "male moan"],
    "licking_sucking":  ["licking", "sucking", "lollipop", "licking sound"],
    "gagging_oral_sex": ["gagging", "gag", "blowjob", "oral sex"],
    "sex_slapping_intercourse": ["sex slap", "skin slap", "slapping skin", "intercourse", "sex sounds"],
    "vibrator":         ["vibrator", "sex toy vibrator", "massager vibration", "vibrator toy"],
}
MINOR = re.compile(r"\b(teen\w*|high ?school\w*|school ?girl\w*|school ?boy\w*|under-?age\w*|minors?|loli\w*|age ?play\w*|"
                   r"little (girl|boy)|child\w*|kids?|toddler\w*|infant\w*|bab(y|ies)|young (girl|boy)|step-?(daughter|son)|"
                   r"daddy'?s little|daughter|incest\w*|1[0-7] ?(yo|y\.o\.?|years? old))\b", re.I)
PHONE = re.compile(r"\b(phone\w*|mobile|cell\w*|smartphone|iphone|android|notification\w*|pager|ringtone|ring|sms|text message)\b", re.I)
SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def licence_of(url: str) -> str | None:
    u = (url or "").lower()
    if "publicdomain/zero" in u: return "CC0"
    if "/licenses/by/" in u: return "CC-BY"
    return None


def log(m): print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def get(url: str, pause: list, timeout: int = 90) -> bytes:
    for attempt in range(6):
        wait = pause[0] - time.time()
        if wait > 0: time.sleep(wait)
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except urllib.error.HTTPError as e:
            if e.code == 429: pause[0] = max(pause[0], time.time() + 30 * (attempt + 1)); continue
            if e.code in (401, 403, 404): raise
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("giving up")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--per-leaf", type=int, default=160, help="sounds downloaded per leaf (windows are cut later)")
    ap.add_argument("--per-user", type=int, default=12, help="sounds per uploader per leaf, for diversity")
    ap.add_argument("--only", default="")
    ap.add_argument("--exclude-ids", type=Path, nargs="*", default=[], help="files of Freesound ids to skip (one per line)")
    ap.add_argument("--min-dur", type=float, default=1.0); ap.add_argument("--max-dur", type=float, default=600.0)
    ap.add_argument("--sleep", type=float, default=1.05)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    token = os.environ["FREESOUND_API_KEY"]
    raw = a.work / "raw"; raw.mkdir(parents=True, exist_ok=True)
    man = a.work / "freesound_p2.jsonl"
    have = [json.loads(l) for l in open(man, encoding="utf-8")] if man.exists() else []
    done = {(r["fs_id"], r["leaf"]) for r in have}
    seen_ids = {r["fs_id"] for r in have}
    skip = set()
    for f in a.exclude_ids: skip |= {int(x) for x in f.read_text().split() if x.strip().isdigit()}
    only = {x.strip() for x in a.only.split(",") if x.strip()} or set(QUERIES)
    pause, st = [0.0], Counter()
    # 1) search (API calls, sequential and rate-limited); 2) download the previews in parallel from the CDN
    todo = []
    for leaf in [l for l in QUERIES if l in only]:
        kept = sum(1 for r in have if r["leaf"] == leaf)
        users = Counter(r["username"] for r in have if r["leaf"] == leaf)
        for q in QUERIES[leaf]:
            page = 1
            while kept < a.per_leaf:
                params = {"query": q, "filter": f'duration:[{a.min_dur} TO {a.max_dur}] license:("Creative Commons 0" OR "Attribution")',
                          "fields": "id,name,tags,description,license,username,duration,previews",
                          "page_size": 150, "page": page, "sort": "score", "token": token}
                try:
                    d = json.loads(get("https://freesound.org/apiv2/search/text/?" + urllib.parse.urlencode(params), pause))
                except Exception as e:
                    log(f"  {leaf} {q!r} p{page}: {type(e).__name__}"); break
                time.sleep(a.sleep)
                res = d.get("results") or []
                for r in res:
                    if kept >= a.per_leaf: break
                    fid = r["id"]
                    if (fid, leaf) in done: continue
                    if fid in skip: st["excluded"] += 1; continue
                    lic = licence_of(r.get("license"))
                    if not lic: st["licence"] += 1; continue
                    text = " ".join([r.get("name") or "", " ".join(r.get("tags") or []), (r.get("description") or "")[:2000]])
                    if MINOR.search(text): st["minor_words"] += 1; continue
                    if leaf == "vibrator" and PHONE.search(text): st["phone"] += 1; continue
                    if users[r.get("username")] >= a.per_user: st["user_cap"] += 1; continue
                    url = (r.get("previews") or {}).get("preview-hq-mp3")
                    if not url: continue
                    done.add((fid, leaf)); users[r.get("username")] += 1; kept += 1
                    todo.append({"fs_id": fid, "uid": f"fs:{fid}", "leaf": leaf, "query": q, "path": str(raw / f"fs_{fid}.mp3"),
                                 "name": r.get("name"), "tags": r.get("tags"), "licence": lic, "licence_url": r.get("license"),
                                 "author": r.get("username"), "username": r.get("username"), "duration": r.get("duration"),
                                 "url": f"https://freesound.org/s/{fid}/", "src": "freesound", "_dl": url})
                if not d.get("next") or not res: break
                page += 1
            if kept >= a.per_leaf: break
        log(f"{leaf}: {kept} sounds found")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lock = __import__("threading").Lock()

    def fetch(r):
        p = Path(r["path"])
        with lock:
            if p.exists() and p.stat().st_size >= 4000: return r, "ok"
        try: audio = get(r["_dl"], [0.0])
        except Exception: return r, "dl_fail"
        if len(audio) < 4000: return r, "tiny"
        tmp = p.with_suffix(".part"); tmp.write_bytes(audio); tmp.replace(p); return r, "ok"
    with open(man, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.threads) as ex:
        for i, f in enumerate(as_completed([ex.submit(fetch, r) for r in todo])):
            r, s = f.result(); st[s] += 1
            if s == "ok":
                r.pop("_dl", None); fh.write(json.dumps(r) + "\n"); fh.flush(); st[r["leaf"]] += 1
            if i % 200 == 0: log(f"  downloaded {i}/{len(todo)}")
    log(f"FREESOUND_P2_DONE {dict(st)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
