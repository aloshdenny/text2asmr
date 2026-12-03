#!/usr/bin/env python3
"""Stems phase 2: cut 5-10 s stem windows out of source recordings (Freesound previews, asmr-yt-chapters chapters, ...).

Input rows (jsonl): {path | hf, leaf, uid, licence, src, [author], [group], [start_s, end_s], [url]}
  path   a local audio file (anything ffmpeg reads); the whole file (or [start_s, end_s]) is decoded and windows are placed
         on its active parts (50 ms frames within 30 dB of the file's loud level and above -65 dBFS).
  hf     "<repo>::<file>" of a Hugging Face dataset: only the windows are fetched (ffmpeg seeks inside the signed CDN
         URL), at random positions inside [start_s, end_s]; a window is kept when at least half of it is active.
A source shorter than --min-win is kept whole when it is at least 1 s long.

Caps: --per-source windows per source, --per-group windows per group (uploader or channel) per leaf, --per-leaf per leaf.
Windows are written as mono 48 kHz mp3 (--kbps) under --out/<leaf>/, and rows (stem_mixer.py fields) to --manifest:
  {uid, path, leaf, legacy, licence, src, author, group, rec, source_uid, source_url, offset_s, dur_ms, start_ms, end_ms, split}
uid is "<source uid>:<offset ms>" (or "<uid>_<ms, 9 digits>" with uid_sep "_", the soundgasm row shape), so train_clap_v8.rec_of() maps a yt window back to its video ("yt:<id>").

  python stem_cut_windows.py sources.jsonl --out <dir>/win --manifest <dir>/windows.jsonl --per-source 3 --per-group 30
"""
from __future__ import annotations
import argparse, json, random, subprocess, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SR = 48000
sys.path.insert(0, str(Path(__file__).resolve().parent))


def decode(src: str, start: float | None = None, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start: cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src]
    if dur: cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True, timeout=600)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors="replace")[:200])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def encode(y: np.ndarray, out: Path, kbps: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp3")
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-c:a", "libmp3lame", "-b:a", f"{kbps}k", str(tmp)], input=y.astype(np.float32).tobytes(), capture_output=True, timeout=300)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors="replace")[:200])
    tmp.replace(out)


def active(y: np.ndarray, ref_db: float | None = None) -> np.ndarray:
    hop = SR // 20; n = len(y) // hop
    if n == 0: return np.zeros(0, bool)
    e = 10 * np.log10(np.mean(y[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    ref = np.percentile(e, 95) if ref_db is None else ref_db
    return (e >= ref - 30) & (e > -65)


_hf_lock = threading.Lock(); _hf_cache: dict[str, tuple[str, float]] = {}


def hf_url(spec: str) -> str:
    """Signed CDN URL for '<repo>::<file>' (cached ~40 min); the token stays in this process."""
    with _hf_lock:
        hit = _hf_cache.get(spec)
        if hit and time.time() - hit[1] < 2400: return hit[0]
    import requests
    from huggingface_hub import hf_hub_url, get_token
    repo, f = spec.split("::", 1)
    u = hf_hub_url(repo, f, repo_type="dataset")
    for _ in range(5):
        try:
            r = requests.head(u, headers={"Authorization": "Bearer " + get_token()}, allow_redirects=False, timeout=60)
            loc = r.headers.get("location")
            if loc:
                if loc.startswith("/"): loc = "https://huggingface.co" + loc
                r2 = requests.head(loc, allow_redirects=False, timeout=60)
                loc = r2.headers.get("location") or loc
                with _hf_lock: _hf_cache[spec] = (loc, time.time())
                return loc
        except Exception: time.sleep(3)
    raise RuntimeError("no url")


def windows_local(r: dict, rng: random.Random, a) -> list[tuple[float, np.ndarray]]:
    s0 = float(r.get("start_s") or 0); s1 = r.get("end_s")
    y = decode(r["path"], s0 or None, (float(s1) - s0) if s1 else None)
    L = len(y) / SR
    if L < 1.0: return []
    if L < a.min_win: return [(s0, y)]
    act = active(y); out = []
    taken = np.zeros(len(act), bool)
    for _ in range(a.per_source * 6):
        if len(out) >= a.per_source: break
        w = rng.uniform(a.min_win, min(a.max_win, L)); nf = int(w * 20)
        if len(act) - nf <= 0: st = 0
        else: st = rng.randrange(0, len(act) - nf + 1)
        if taken[st:st + nf].any() or act[st:st + nf].mean() < a.min_active: continue
        taken[st:st + nf] = True; out.append((s0 + st / 20, y[st * SR // 20: st * SR // 20 + int(w * SR)]))
    return out


def windows_hf(r: dict, rng: random.Random, a) -> list[tuple[float, np.ndarray]]:
    s0, s1 = float(r.get("start_s") or 0), float(r["end_s"])
    span = s1 - s0
    if span < a.min_win: return []
    out, used = [], []
    for _ in range(a.per_source * 3):
        if len(out) >= a.per_source: break
        w = rng.uniform(a.min_win, min(a.max_win, span)); st = s0 + rng.uniform(0, span - w)
        if any(abs(st - u) < a.max_win for u in used): continue
        try: y = decode(hf_url(r["hf"]), st, w)
        except Exception: continue
        used.append(st)
        if len(y) < SR * a.min_win * 0.9 or 10 * np.log10(np.mean(y.astype(np.float64) ** 2) + 1e-12) < -62 or active(y).mean() < a.min_active:
            continue      # too short, near silent, or mostly gaps
        out.append((st, y))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", type=Path)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--min-win", type=float, default=5.0); ap.add_argument("--max-win", type=float, default=10.0)
    ap.add_argument("--min-active", type=float, default=0.5)
    ap.add_argument("--per-source", type=int, default=3); ap.add_argument("--per-group", type=int, default=30)
    ap.add_argument("--per-leaf", type=int, default=400)
    ap.add_argument("--kbps", type=int, default=160); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from stem_mixer import leaf_legacy
    legacy = leaf_legacy()
    rows = [json.loads(l) for l in open(a.sources, encoding="utf-8")]
    random.Random(a.seed).shuffle(rows)
    have = [json.loads(l) for l in open(a.manifest, encoding="utf-8")] if a.manifest.exists() else []
    done_src = {(h["source_uid"], h["leaf"], h.get("source_start")) for h in have}
    n_leaf = Counter(h["leaf"] for h in have); n_group = Counter((h["leaf"], h["group"]) for h in have)
    lock = threading.Lock(); st = Counter()

    def job(i, r):
        key = (r["uid"], r["leaf"], r.get("start_s")); grp = r.get("group") or r.get("author") or r["uid"]
        with lock:
            if key in done_src or n_leaf[r["leaf"]] >= a.per_leaf or n_group[(r["leaf"], grp)] >= a.per_group: return []
        rng = random.Random(f"{a.seed}:{r['uid']}:{r['leaf']}")
        try: ws = (windows_hf if r.get("hf") else windows_local)(r, rng, a)
        except Exception as e: st["decode_fail"] += 1; return []
        res = []
        for off, y in ws:
            with lock:
                if n_leaf[r["leaf"]] >= a.per_leaf or n_group[(r["leaf"], grp)] >= a.per_group: break
                n_leaf[r["leaf"]] += 1; n_group[(r["leaf"], grp)] += 1
            peak = float(np.max(np.abs(y))) or 1.0
            if peak > 0.99: y = y * (0.99 / peak)
            ms = int(round(off * 1000)); uid = f"{r['uid']}_{ms:09d}" if r.get("uid_sep") == "_" else f"{r['uid']}:{ms}"
            path = a.out / r["leaf"].replace("*", "any") / (uid.replace(":", "_").replace("/", "_") + ".mp3")
            try: encode(y, path, a.kbps)
            except Exception: st["encode_fail"] += 1; continue
            dur = int(len(y) * 1000 / SR)
            res.append({"uid": uid, "path": str(path), "leaf": r["leaf"], "legacy": legacy.get(r["leaf"], "something else"),
                        "licence": r["licence"], "licence_url": r.get("licence_url"), "src": r["src"], "author": r.get("author"), "group": grp,
                        "rec": r.get("rec") or r["uid"], "source_uid": r["uid"], "source_start": r.get("start_s"), "source_url": r.get("url"), "title": r.get("title"),
                        "offset_s": round(off, 3), "dur_ms": dur, "start_ms": 0, "end_ms": dur, "split": "train"})
        return res

    t0 = time.time()
    with open(a.manifest, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(job, i, r) for i, r in enumerate(rows)]
        for k, f in enumerate(as_completed(futs)):
            for w in f.result():
                fh.write(json.dumps(w) + "\n"); st[w["leaf"]] += 1
            fh.flush()
            if k % 100 == 0: print(f"{k}/{len(rows)} {time.time() - t0:.0f}s {sum(st.values())} windows", flush=True)
    print("CUT_DONE", dict(st), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
