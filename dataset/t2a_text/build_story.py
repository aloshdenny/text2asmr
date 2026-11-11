#!/usr/bin/env python3
"""Story-mode text records from real performances (DATASET_PLAN.md §6.2, steps 1-2).

  creator  aoxo/t2a-mommy + aoxo/t2a-daddy (public HF): titled recordings only (the title is the scenario). Words from
           <file>.json, gap events from labels/qwen3omni*.jsonl (legacy labels). Default register nsfw; sfw only when
           the title says SFW *and* no moaning tag *and* no explicit term in the transcript.
  yt       YouTube whisper ASMR (gs://superfloat-t2a-whisper): words from align/<id>.json, gap events from
           fused/gap_tags.jsonl (ontology v2.1 leaves, strong + medium tiers), gaps with words inside
           (gap_words.jsonl) are ASR gaps. Default register sfw.

Every record passes: the title screen, the project blocklists, the transcript screens (TERMS / AGES /
PARENT_INCEST + EXTRA_AGES) on the full script, the same screens on each prompt, and an English check.
Blocked or non-English recordings are counted, never written.

  python build_story.py creator --sfw 200 --nsfw 200 --out ../out/pilot/story_creator.jsonl
  python build_story.py yt --limit 0 --out ../out/pilot/story_yt.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, SCHEMA_VERSION, ontology, read_jsonl, split_of, stable_hash, write_jsonl  # noqa: E402
import screens  # noqa: E402
import tags  # noqa: E402
from prompts import make_prompts, parse_title  # noqa: E402

HASHED = re.compile(r"^[0-9a-f]{40}\.(m4a|mp3)$")
LABEL_FILES = {"t2a-mommy": ["qwen3omni.jsonl", "qwen3omni_expansion.jsonl", "qwen3omni_expansion.s0.jsonl",
                             "qwen3omni_expansion.s1.jsonl"],
               "t2a-daddy": ["qwen3omni.jsonl"]}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def full_screens(title: str, text: str, prompts: list[dict], rec: str) -> dict:
    s = {"title": screens.screen_title(title)["title"]}
    s["blocklists"] = "block" if screens.recording_blocked(rec) else "pass"
    for k, v in screens.screen_text(text).items():
        s["script_" + k] = v
    pv = [screens.screen_text(p["text"]) for p in prompts]
    for k in ("terms", "ages", "parent_incest", "ages_extra"):
        s["prompt_" + k] = "block" if any(x[k] == "block" for x in pv) else "pass"
    s["semantic"] = "not_run"
    s["version"] = screens.SCREENS_VERSION
    return s


def record(kind, rid, title, words, events, register, reg_reason, delivery, audio, audio_kind, voice, prov, licence,
           group, text_sfw_drop=0):
    body, wins, st = tags.build(words, events)
    script = tags.header("story", register, delivery) + "\n" + body
    prompts = make_prompts(title, register, "creator" if kind == "creator" else "yt")
    plain = " ".join(w["word"] for w in words)
    scr = full_screens(title, plain, prompts, prov["item"])
    bad_model = sum(not tags.model_text_ok(w["text"]) for w in wins)
    dur = (words[-1]["end"] - words[0]["start"]) if words else 0.0
    return {
        "id": rid, "schema": SCHEMA_VERSION, "mode": "story", "register": register, "register_reason": reg_reason,
        "lang": "en",
        "input": {"prompts": prompts, "prompt_source": "title_template", "title": title,
                  "title_parse": parse_title(title, "creator" if kind == "creator" else "yt")},
        "response": {"script": script, "model_windows": wins,
                     "words": [[w["word"], [round(w["start"], 3), round(w["end"], 3)]] for w in words],
                     "events": events, "audio": audio, "audio_kind": audio_kind, "voice": voice,
                     "speech_s": round(sum(w["end"] - w["start"] for w in words), 1), "span_s": round(dur, 1),
                     "n_words": len(words)},
        "provenance": prov, "licence": licence, "screens": scr,
        "quality": {"asr_gaps": st["asr_gaps"], "windows": st["windows"], "windows_dropped": st["windows_dropped"],
                    "windows_looped": st["windows_looped"],
                    "model_text_bad": bad_model, "sfw_dropped_events": text_sfw_drop,
                    "wer": None, "tag_precision_vs_votes": None, "board_ab": None},
        "split": split_of(group),
        "ontology": ontology()["version"], "tag_version": tags.TAG_VERSION if hasattr(tags, "TAG_VERSION") else 1,
    }


# ---------------------------------------------------------------- creator corpora
def creator_candidates(rng, require: set[str] | None = None) -> dict[str, list[tuple[str, str]]]:
    """register guess -> [(repo, audio path)] for titled, unblocked recordings, one list per creator.
    require: only recordings with Qwen gap labels (otherwise every gap would become a bare pause)."""
    by: dict[str, dict[str, list]] = {"sfw": defaultdict(list), "nsfw": defaultdict(list)}
    c = Counter()
    for repo in ("t2a-mommy", "t2a-daddy"):
        files = {r["path"] for r in read_jsonl(DATA / "index" / f"{repo}_files.jsonl")}
        for p in files:
            b = p.split("/")[-1]
            if "/" not in p or not b.endswith((".m4a", ".mp3")) or p.startswith(("labels/", ".")):
                continue
            c["audio"] += 1
            if HASHED.match(b):
                c["hashed (no title)"] += 1; continue
            if p + ".json" not in files:
                c["no transcript"] += 1; continue
            if screens.screen_title(p)["title"] == "block":
                c["blocked: title"] += 1; continue
            if screens.recording_blocked(p):
                c["blocked: blocklist"] += 1; continue
            if require is not None and p not in require:
                c["no gap labels"] += 1; continue
            reg ="sfw" if parse_title(b)["title_sfw"] else "nsfw"
            by[reg][p.split("/")[0] + "@" + repo].append((repo, p))
            c["candidate " + reg] += 1
    log(f"creator candidates: {dict(c)}")
    return by


def pick(by_creator: dict[str, list], n: int, rng) -> list[tuple[str, str]]:
    """One recording per creator (round-robin over shuffled creators) until n, alternating repos for balance."""
    creators = sorted(by_creator)
    rng.shuffle(creators)
    out, rnd = [], 0
    while len(out) < n and rnd < 50:
        for cr in creators:
            items = sorted(by_creator[cr])
            random.Random(stable_hash(cr)).shuffle(items)
            if rnd < len(items):
                out.append(items[rnd])
                if len(out) >= n:
                    break
        rnd += 1
    return out[:n]


UID = re.compile(r'"uid":\s*"(.*?)_(\d+)"')


def _label_lines():
    """(source, line) for every Qwen label row; the source is the uid minus its _<ms> suffix (some files have no
    'source' field)."""
    for repo, files in LABEL_FILES.items():
        for f in files:
            p = DATA / "labels" / repo / "labels" / f
            if not p.exists():
                log(f"missing {p}"); continue
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    m = UID.search(line)
                    if m:
                        yield m.group(1), line


def labelled_sources() -> set[str]:
    return {s for s, _ in _label_lines()}


def load_qwen(sources: set[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for src, line in _label_lines():
        if src not in sources:
            continue
        r = json.loads(line)
        lab = r.get("label")
        if not lab or lab in ("silence", "other sound"):
            continue
        ms = int(r["uid"].rsplit("_", 1)[1])
        out[src].append({"label": lab, "level": "legacy", "t": [ms / 1000, None], "tier": "model",
                         "src": r.get("labeler", "qwen3-omni")})
    for v in out.values():
        v.sort(key=lambda e: e["t"][0])
    return out


KEEP_JSON = True       # --no-keep-json: delete each downloaded transcript once parsed (full runs; disk)
EMBED_WORDS = True     # --no-embed-words: records point at the corpus transcript instead of copying the timings


def fetch_words(repo: str, path: str) -> list[dict] | None:
    from huggingface_hub import hf_hub_download
    err = None
    for attempt in range(5):
        try:
            p = hf_hub_download(f"aoxo/{repo}", path + ".json", repo_type="dataset", token=False,
                                local_dir=str(DATA / "hf_json" / repo))
            d = json.load(open(p, encoding="utf-8"))
            if not KEEP_JSON:
                Path(p).unlink(missing_ok=True)
            ws = d if isinstance(d, list) else d.get("words", [])
            return sorted([w for w in ws if w.get("type", "word") == "word" and w.get("word")],
                          key=lambda w: w["start"])
        except Exception as e:  # 429s and transient errors back off
            time.sleep(5 * (attempt + 1))
            err = e
    log(f"fetch failed {repo}/{path}: {err}")
    return None


def done_ids(out: Path) -> set[str]:
    if not out.exists():
        return set()
    return {json.loads(l)["provenance"]["item"] for l in open(out, encoding="utf-8") if l.strip()}


def run_creator(a) -> int:
    global KEEP_JSON, EMBED_WORDS
    KEEP_JSON, EMBED_WORDS = a.keep_json, a.embed_words
    rng = random.Random(a.seed)
    req = None
    if a.require_labels:
        req = labelled_sources()
        log(f"{len(req)} recordings have Qwen gap labels")
    by = creator_candidates(rng, req)
    if a.all:
        chosen = [(g, x) for g in ("sfw", "nsfw") for cr in sorted(by[g]) for x in sorted(by[g][cr])]
    else:
        chosen = [("sfw", x) for x in pick(by["sfw"], a.sfw, rng)] + [("nsfw", x) for x in pick(by["nsfw"], a.nsfw, rng)]
    done = done_ids(a.out) if a.resume else set()
    if not a.resume and a.out.exists():
        a.out.unlink()
    chosen = [x for x in chosen if x[1][1] not in done]
    log(f"chosen {len(chosen)} recordings ({len(done)} already done); loading Qwen gap labels")
    ev = load_qwen({p for _, (_, p) in chosen})
    log(f"labels for {len(ev)} / {len(chosen)} recordings")
    c = Counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "a", encoding="utf-8", newline="\n") as fout:
        for i in range(0, len(chosen), a.chunk):
            part = chosen[i: i + a.chunk]
            words = list(ex.map(lambda x: fetch_words(*x[1]), part))
            for rec in creator_records(part, words, ev, c):
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            log(f"{min(i + a.chunk, len(chosen))}/{len(chosen)} {dict(c)}")
    log(f"done -> {a.out}; {dict(c)}")
    return 0


def creator_records(part, words, ev, c):
    for (guess, (repo, path)), ws in zip(part, words):
        if not ws:
            c["drop: no words"] += 1; continue
        plain = " ".join(w["word"] for w in ws)
        if not screens.english_ok(plain):
            c["drop: not english"] += 1; continue
        events = ev.get(path, [])
        nsfw_t = tags.nsfw_tags(events)
        expl = screens.explicit_hits(plain)
        if guess == "sfw" and not nsfw_t and expl["strong"] == 0 and expl["weak"] <= 2:
            reg, why = "sfw", f"title says SFW; no moaning tag; explicit {expl}"
        elif guess == "sfw":
            reg, why = "nsfw", f"title says SFW but {len(nsfw_t)} nsfw tags / explicit {expl}"
        else:
            reg, why = "nsfw", "creator corpus default (title not marked SFW)"
        creator = path.split("/")[0]
        title = path.split("/")[-1]
        rid = f"story-cr-{stable_hash(repo + path):08x}"
        rec = record("creator", rid, title, ws, events, reg, why, "whisper",
                     f"hf://datasets/aoxo/{repo}/{path}", "real_performance",
                     {"id": f"creator:{creator}", "synthetic": False,
                      "note": "real performer; re-voice into a companion voice before use (D5)"},
                     {"source": f"aoxo/{repo}", "item": path, "creator": creator, "title": title,
                      "transcript": "faster-whisper large-v3 (corpus)", "events": "qwen3-omni legacy labels",
                      "derived_by": ["build_story.py creator"]},
                     {"id": "creator-terms", "commercial_ok": False,
                      "notes": "HF card says apache-2.0, but the audio and scripts are the creators'; rights not cleared (D1/D2)"},
                     creator)
        if not screens.passed({k: v for k, v in rec["screens"].items() if k != "version"}):
            c["drop: screen " + ",".join(k for k, v in rec["screens"].items() if v == "block")] += 1
            continue
        if not EMBED_WORDS:
            rec["response"]["words"] = None
            rec["response"]["words_ref"] = f"hf://datasets/aoxo/{repo}/{path}.json"
        c[f"keep {reg}"] += 1
        yield rec


# ---------------------------------------------------------------- YouTube whisper set
def yt_titles() -> dict[str, dict]:
    t: dict[str, dict] = {}
    for f in ("candidates.jsonl", "screened.jsonl", "screened_laptop.jsonl"):
        for r in read_jsonl(DATA / "gcs" / f):
            if r.get("id") and r.get("title"):
                t.setdefault(r["id"], {"title": r["title"], "channel": r.get("channel") or r.get("channel_id") or "?"})
    for r in read_jsonl(DATA / "gcs" / "windows.jsonl"):
        vid = r.get("source", "").split(".")[0]
        if vid and r.get("title") and vid not in t:
            t[vid] = {"title": r["title"], "channel": r.get("creator") or "?"}
    return t


def run_yt(a) -> int:
    titles = yt_titles()
    fused: dict[str, list[dict]] = defaultdict(list)
    for r in read_jsonl(DATA / "gcs" / "fused" / "gap_tags.jsonl"):
        if r.get("tier") not in ("strong", "medium") or not r.get("tag"):
            continue
        vid, ms = r["uid"].rsplit("_", 1)
        fused[vid.split(".")[0]].append({"label": r["tag"], "level": "leaf", "t": [int(ms) / 1000, None],
                                         "tier": r["tier"], "src": "fused:gemini3flash+clap-v9"})
    inside: dict[str, list[float]] = defaultdict(list)
    for r in read_jsonl(DATA / "gcs" / "gap_words.jsonl"):
        if r.get("inside"):
            vid, ms = r["uid"].rsplit("_", 1)
            inside[vid.split(".")[0]].append(int(ms) / 1000)
    files = sorted((DATA / "gcs" / "align").glob("*.json"))
    if a.limit:
        files = files[: a.limit]
    c, rows = Counter(), []
    for f in files:
        vid = f.stem.split(".")[0]
        meta = titles.get(vid)
        if not meta:
            c["drop: no title"] += 1; continue
        if screens.screen_title(meta["title"])["title"] == "block" or screens.recording_blocked("yt:" + vid):
            c["drop: title/blocklist"] += 1; continue
        d = json.load(open(f, encoding="utf-8"))
        ws = sorted([w for w in (d if isinstance(d, list) else d.get("words", []))
                     if w.get("type", "word") == "word" and w.get("word")], key=lambda w: w["start"])
        if len(ws) < 30:
            c["drop: <30 words"] += 1; continue
        plain = " ".join(w["word"] for w in ws)
        if not screens.english_ok(plain):
            c["drop: not english"] += 1; continue
        events = sorted(fused.get(vid, []), key=lambda e: e["t"][0])
        # gaps where the verifier heard words are ASR gaps, not events
        events += [{"label": "whispering", "level": "leaf", "t": [t, None], "tier": "verify", "src": "gap_words"}
                   for t in inside.get(vid, [])]
        events.sort(key=lambda e: e["t"][0])
        strong_nsfw = [e for e in events if e["tier"] == "strong" and tags.nsfw_tags([e])]
        expl = screens.explicit_hits(plain)
        dropped = 0
        if strong_nsfw or expl["strong"] >= 2 or 2 * expl["strong"] + expl["weak"] >= 8:
            reg, why = "nsfw", f"{len(strong_nsfw)} strong nsfw-hint tags / explicit {expl}"
        else:
            reg, why = "sfw", f"YouTube whisper ASMR; no strong nsfw-hint tag; explicit {expl}"
            keep = [e for e in events if not tags.nsfw_tags([e])]
            dropped = len(events) - len(keep)
            events = keep                                  # medium-tier nsfw-hint guesses become plain pauses
        rid = f"story-yt-{vid}"
        rec = record("yt", rid, meta["title"], ws, events, reg, why, "whisper",
                     f"gs://superfloat-t2a-whisper/audio/{vid}.m4a", "real_performance",
                     {"id": f"yt:{meta['channel']}", "synthetic": False,
                      "note": "real YouTube creator; re-voice into a companion voice before use (D5)"},
                     {"source": "youtube-whisper-asmr", "item": "yt:" + vid, "creator": meta["channel"],
                      "title": meta["title"], "transcript": "faster-/mlx-whisper (align/)",
                      "events": "fused gap tags v2.1 (strong+medium)", "derived_by": ["build_story.py yt"]},
                     {"id": "youtube-uploader", "commercial_ok": False, "notes": "uploader's rights; not licensed"},
                     meta["channel"], dropped)
        if not screens.passed({k: v for k, v in rec["screens"].items() if k != "version"}):
            c["drop: screen " + ",".join(k for k, v in rec["screens"].items() if v == "block")] += 1
            continue
        c[f"keep {reg}"] += 1
        rows.append(rec)
    n = write_jsonl(a.out, rows)
    log(f"wrote {n} -> {a.out}; {dict(c)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("creator")
    c.add_argument("--sfw", type=int, default=200)
    c.add_argument("--nsfw", type=int, default=200)
    c.add_argument("--seed", type=int, default=11)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--require-labels", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--all", action="store_true", help="every candidate, not a per-creator sample")
    c.add_argument("--chunk", type=int, default=400)
    c.add_argument("--resume", action="store_true", help="append, skipping recordings already in --out")
    c.add_argument("--keep-json", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--embed-words", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--out", type=Path, required=True)
    y = sub.add_parser("yt")
    y.add_argument("--limit", type=int, default=0)
    y.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return run_creator(a) if a.cmd == "creator" else run_yt(a)


if __name__ == "__main__":
    raise SystemExit(main())
