#!/usr/bin/env python3
"""Download discover_yt_whisper.py's candidates (audio only) and keep the ones that really are whispered.

Runs on the Mac: the research server's disks are full (2026-11-10), and yt-dlp can read the YouTube session straight
from the browser here (--cookies-browser brave; only used once YouTube asks for it). One video at a time, a pause
between fetches, and every block ("Sign in to confirm", 429) doubles a sleep that a success resets.

Screen: six 40 s pieces spread over the video's middle 80%, pooled, voiced share by pyin (whisper_voicing.py).
Titles say "whisper" for videos that are half soft-spoken; anything over --max-voiced is deleted at once and only
its id and score are kept. Results go to screened.jsonl; kept audio stays in <work>/audio/<id>.m4a.

  python download_yt_whisper.py --candidates ~/t2a_local/whisper/candidates.jsonl --work ~/t2a_local/whisper --target-h 120
"""
from __future__ import annotations
import argparse, json, os, random, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from whisper_voicing import SR, decode, voiced_mask

BLOCK = ("confirm you’re not a bot", "HTTP Error 429", "Too Many Requests", "page needs to be reloaded", "confirm you're not a bot")


def screen(path: str, dur_s: float) -> dict:
    act, voi = [], []
    for k in range(6):
        t = dur_s * (0.1 + 0.8 * k / 5)
        try: y = decode(path, max(0.0, t - 20), 40)
        except subprocess.CalledProcessError: continue
        a, v = voiced_mask(y, SR); act.append(a); voi.append(v)
    if not act: return {"voiced": None, "active_s": 0.0}
    a, v = np.concatenate(act), np.concatenate(voi)
    return {"voiced": round(float(v[a].mean()), 3) if a.any() else None, "active_s": round(float(a.sum()) * 0.02, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--target-h", type=float, default=120.0, help="stop once this many hours of kept video are on disk")
    ap.add_argument("--max-voiced", type=float, default=0.25)
    ap.add_argument("--min-active-s", type=float, default=60.0, help="of the 240 s screened, at least this much must be sound")
    ap.add_argument("--pause", type=float, default=8.0)
    ap.add_argument("--cookies-browser", default="brave", help="'' never uses cookies")
    ap.add_argument("--ytdlp", default="/opt/homebrew/bin/yt-dlp")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reverse", action="store_true", help="walk the shuffled list from the far end (a second machine)")
    ap.add_argument("--peer", type=Path, nargs="*", default=[],
                    help="the other machine's screened.jsonl (synced copy): its videos are skipped here")
    a = ap.parse_args()
    (a.work / "audio").mkdir(parents=True, exist_ok=True)
    out = a.work / "screened.jsonl"
    seen = {json.loads(l)["id"]: json.loads(l) for l in out.open()} if out.exists() else {}
    kept_h = sum(r["min"] for r in seen.values() if r.get("keep")) / 60
    cands = [json.loads(l) for l in a.candidates.open()]
    random.Random(0).shuffle(cands)                          # spread channels and queries over time
    if a.reverse: cands.reverse()

    def peer_ids() -> set:
        ids = set()
        for f in a.peer:
            if f.exists(): ids |= {json.loads(l)["id"] for l in f.open() if l.strip()}
        return ids
    use_cookies, backoff, pending = False, 60.0, []
    pool = ProcessPoolExecutor(a.workers)

    def collect(wait=False):
        nonlocal kept_h
        for f, c, p in list(pending):
            if not (wait or f.done()): continue
            pending.remove((f, c, p))
            try: s = f.result()
            except Exception as e: s = {"voiced": None, "active_s": 0.0, "error": str(e)[:120]}
            keep = s["voiced"] is not None and s["voiced"] <= a.max_voiced and s["active_s"] >= a.min_active_s
            if not keep: p.unlink(missing_ok=True)
            r = {**c, **s, "keep": keep}; seen[c["id"]] = r
            with out.open("a") as fh: fh.write(json.dumps(r) + "\n")
            if keep: kept_h += c["min"] / 60
            print(f"  {'KEEP' if keep else 'drop'} {c['id']} voiced {s['voiced']} active {s['active_s']} s | {c['title'][:60]} | kept {kept_h:.1f} h", flush=True)

    for i, c in enumerate(cands):
        if kept_h >= a.target_h: break
        if i % 10 == 0: peers = peer_ids()
        if c["id"] in seen or c["id"] in peers: continue
        collect()
        p = a.work / "audio" / f"{c['id']}.m4a"
        cmd = [a.ytdlp, "-f", "ba[ext=m4a]/ba", "-o", str(p), "--no-playlist", "--no-warnings", "--quiet",
               "--sleep-requests", "1", "--retries", "3"]
        if use_cookies and a.cookies_browser: cmd += ["--cookies-from-browser", a.cookies_browser]
        r = subprocess.run(cmd + [f"https://www.youtube.com/watch?v={c['id']}"], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0 or not p.exists():
            err = (r.stderr or "").strip()
            if "cookies database" in err or "Operation not permitted" in err:   # browser cookies unreadable here
                print(f"  {err[:160]}\n  no usable browser cookies: waiting blocks out instead", flush=True)
                a.cookies_browser = ""; use_cookies = False
                print(f"  blocked: sleeping {backoff:.0f} s", flush=True)
                time.sleep(backoff); backoff = min(backoff * 2, 3600)
                continue
            if any(b in err for b in BLOCK):
                if not use_cookies and a.cookies_browser:
                    use_cookies = True; print("  YouTube asks to sign in: using the browser session from now on", flush=True)
                else:
                    print(f"  blocked: sleeping {backoff:.0f} s ({err[:120]})", flush=True)
                    time.sleep(backoff); backoff = min(backoff * 2, 3600)
                continue                                      # not recorded: a rerun retries it
            r_ = {**c, "keep": False, "error": err[:200]}; seen[c["id"]] = r_
            with out.open("a") as fh: fh.write(json.dumps(r_) + "\n")
            print(f"  fail {c['id']}: {err[:120]}", flush=True)
            continue
        backoff = 60.0
        pending.append((pool.submit(screen, str(p), c["min"] * 60), c, p))
        time.sleep(a.pause)
    collect(wait=True)
    print(f"DOWNLOAD_DONE kept {kept_h:.1f} h from {sum(1 for r in seen.values() if r.get('keep'))} videos", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
