#!/usr/bin/env python3
"""Stream consented YouTube ASMR voices (other languages / accented English) into a private HF dataset, one channel at a
time with a small local footprint; resumable via the ledger and the Hub (videos already uploaded are skipped).

Per channel: list up to --list uploads, drop minor-coded titles (content_filter.blocked_title) and no-talking videos,
keep talking videos of 2-180 min, most-viewed first, until --hours-per-channel (videos already on the Hub count toward
it). Audio only (bestaudio, kept as downloaded), plus a sidecar json (title, channel, url, voice group, duration) so
language / accent labels travel with the file.

YouTube's bot check ("Sign in to confirm you're not a bot") blocks an IP for a while: the worker backs off (15 min,
doubling to 2 h) and retries the same video instead of skipping, and a channel is only written to the ledger when it
was not cut short by a block. --proxy routes yt-dlp through e.g. an ssh -D tunnel, so a second worker on another IP
can take the other half of the plan (--shard 1/2) while uploads still go from this machine.

  python acquire_yt_accents.py --plan yt_plan.jsonl --work ~/t2a_local/accent_acq/yt --repo aoxo/t2a-accents --shard 0/2
  python acquire_yt_accents.py ... --shard 1/2 --proxy socks5://127.0.0.1:1080
plan rows: {"creator", "url" (channel), "voice"}"""
from __future__ import annotations
import argparse, json, re, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from content_filter import blocked_title
from huggingface_hub import HfApi, CommitOperationAdd

NO_TALK = re.compile(r"no talking|sin hablar|sem falar|sans parler|ohne reden|senza parlare|без слов|노토킹|토킹 없|音のみ|无人声|no talk", re.I)
BOT = re.compile(r"confirm you.re not a bot|HTTP Error 429|Too Many Requests", re.I)
YTDLP = shutil.which("yt-dlp", path=str(Path.home() / ".local/bin")) or "yt-dlp"


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def safe(s: str) -> str: return re.sub(r"[^\w.-]+", "_", s, flags=re.UNICODE).strip("_")[:80] or "channel"


class Blocked(Exception): pass


def ytdlp(args, proxy, timeout):
    return subprocess.run([YTDLP, "--no-warnings", *(["--proxy", proxy] if proxy else []), *args], capture_output=True, text=True, timeout=timeout)


def list_uploads(url: str, n: int, proxy) -> list[dict]:
    r = ytdlp(["--flat-playlist", "-J", "--playlist-end", str(n), url.rstrip("/") + "/videos"], proxy, 900)
    if BOT.search(r.stderr): raise Blocked(r.stderr.strip()[-150:])
    try: return json.loads(r.stdout).get("entries") or []
    except Exception:   # no JSON at all = network/proxy failure, not an empty channel: wait and retry, never mark it done
        raise Blocked("listing failed: " + (r.stderr.strip()[-120:] or f"exit {r.returncode}"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", required=True); ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--repo", default="aoxo/t2a-accents"); ap.add_argument("--hours-per-channel", type=float, default=30.0)
    ap.add_argument("--list", type=int, default=600); ap.add_argument("--min-free-gb", type=float, default=8.0); ap.add_argument("--batch-files", type=int, default=8)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--proxy", default=None); ap.add_argument("--sleep", type=float, default=8.0)
    ap.add_argument("--consent", default="creator greenlight (user-stated 2026-12-11)")
    ap.add_argument("--all-videos", action="store_true", help="keep no-talking videos too (expressive creators: growls, screams, laughs)")
    ap.add_argument("--min-dur", type=float, default=120.0)
    a = ap.parse_args(); a.work.mkdir(parents=True, exist_ok=True); api = HfApi()
    k, n_shards = map(int, a.shard.split("/")); ledger = a.work / f"acquired_yt_v2_{k}of{n_shards}.jsonl"
    done = {json.loads(l)["creator"] for l in open(ledger)} if ledger.exists() else set()
    plan = [p for i, p in enumerate(json.loads(l) for l in open(a.plan)) if i % n_shards == k]
    log(f"shard {a.shard}: {len(plan)} channels, {len(done)} done, yt-dlp {YTDLP}, proxy {a.proxy or 'none'}")
    backoff = 900

    def blocked_wait(why):
        nonlocal backoff
        log(f"blocked ({why[:90]}); sleeping {backoff // 60} min"); time.sleep(backoff); backoff = min(backoff * 2, 7200)

    for p in plan:
        who = p["creator"]
        if who in done or not p.get("url"): continue
        base = f"youtube/{safe(who)}/"
        try: have = {Path(f.path).stem for f in api.list_repo_tree(a.repo, path_in_repo=base.rstrip("/"), repo_type="dataset") if f.path.endswith(".json")}
        except Exception: have = set()
        while True:
            try: es = list_uploads(p["url"], a.list, a.proxy); break
            except Blocked as b: blocked_wait(str(b))
        es = [e for e in es if e.get("id") and e.get("duration")]
        keep, skipped = [], 0
        for e in es:
            t = e.get("title") or ""
            if blocked_title(t): skipped += 1; continue
            if (NO_TALK.search(t) and not a.all_videos) or not (a.min_dur <= e["duration"] <= 10800): continue
            keep.append(e)
        pref = re.compile(p["prefer"], re.I) if p.get("prefer") else None   # titles naming the creator's sound first, then views
        keep.sort(key=lambda e: (not (pref and pref.search(e.get("title") or "")), -(e.get("view_count") or 0)))         # the creator's best-known talking videos first
        secs = sum(e["duration"] for e in keep if e["id"] in have)
        cdir = a.work / safe(who); cdir.mkdir(exist_ok=True); ops, n, gb, fails = [], 0, 0.0, 0

        def flush():
            nonlocal ops
            if not ops: return
            for i in range(4):
                try: api.create_commit(repo_id=a.repo, repo_type="dataset", operations=ops, commit_message=f"youtube: {who} (+{len(ops) // 2} videos)"); break
                except Exception as ex: log(f"{who}: commit retry {i}: {str(ex)[:100]}"); time.sleep(30 * (i + 1))
            else:   # never delete files the hub did not take (e.g. storage quota): stop with them on disk
                log(f"{who}: commit failed 4 times; stopping with {len(ops)} files kept"); raise SystemExit(2)
            for op in ops: Path(op.path_or_fileobj).unlink(missing_ok=True)
            ops = []
        for e in keep:
            if secs >= a.hours_per_channel * 3600: break
            if e["id"] in have: continue
            if shutil.disk_usage(a.work).free / 1e9 < a.min_free_gb:
                flush()
                if shutil.disk_usage(a.work).free / 1e9 < a.min_free_gb: log("disk low: stopping"); return
            for attempt in range(6):
                time.sleep(a.sleep)
                r = ytdlp(["-q", "-f", "bestaudio", "-o", str(cdir / "%(id)s.%(ext)s"), "--", e["id"]], a.proxy, 3600)
                if not BOT.search(r.stderr): backoff = 900; break
                flush(); blocked_wait(r.stderr.strip()[-120:])
            got = [f for f in cdir.glob(f"{e['id']}.*") if not f.name.endswith((".part", ".json", ".ytdl"))]
            if r.returncode or not got:
                fails += 1; log(f"{who}: download failed {e['id']}: {r.stderr.strip()[-120:]}"); continue
            f = got[0]; side = cdir / f"{e['id']}.json"
            side.write_text(json.dumps({"id": e["id"], "title": e.get("title"), "channel": who, "url": f"https://www.youtube.com/watch?v={e['id']}",
                                        "voice": p.get("voice"), "duration": e["duration"], "views": e.get("view_count"),
                                        "consent": a.consent}, ensure_ascii=False))
            ops += [CommitOperationAdd(path_in_repo=base + f.name, path_or_fileobj=str(f)), CommitOperationAdd(path_in_repo=base + side.name, path_or_fileobj=str(side))]
            secs += e["duration"]; n += 1; gb += f.stat().st_size / 1e9
            if len(ops) >= 2 * a.batch_files: flush()
        flush(); shutil.rmtree(cdir, ignore_errors=True)
        if n == 0 and not have: log(f"{who}: nothing listed or downloaded; not marking done"); continue   # empty list = blocked, retry next run
        with open(ledger, "a") as fh: fh.write(json.dumps({"creator": who, "voice": p.get("voice"), "new_videos": n, "had": len(have), "hours_total": round(secs / 3600, 2),
                                                           "gb_new": round(gb, 3), "talking_videos_listed": len(keep), "fails": fails,
                                                           "skipped_by_filter": skipped, "ts": time.strftime("%F %T")}, ensure_ascii=False) + "\n")
        log(f"{who} [{p.get('voice')}]: +{n} videos ({len(have)} already), {secs / 3600:.1f} h total, +{gb:.2f} GB, {fails} failed"
            + (f"; {skipped} titles blocked" if skipped else ""))
    log("ACQUIRE_YT_DONE")


if __name__ == "__main__": main()
