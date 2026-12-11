#!/usr/bin/env python3
"""Stream soundgasm creators from expansion_plan.jsonl into aoxo/t2a-mommy (female) / aoxo/t2a-daddy (male). DO-box friendly:
one creator at a time, small local footprint, HF commits in batches, resumable via acquired.jsonl. Skips creators already on the Hub."""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soundgasm_downloader as dl
from content_filter import blocked_title
from huggingface_hub import HfApi, CommitOperationAdd
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", default="expansion_plan.jsonl"); ap.add_argument("--work", type=Path, default=Path("/root/t2a/acq"))
    ap.add_argument("--max-gb", type=float, default=1000.0, help="stop after this many GB pushed in this run (the ledger total does not count)"); ap.add_argument("--batch-files", type=int, default=12); ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--only-repo", default=""); ap.add_argument("--cap-files", type=int, default=150); a = ap.parse_args(); a.work.mkdir(parents=True, exist_ok=True)
    api = HfApi(); ledger = a.work / "acquired.jsonl"; done_creators = set(); pushed_gb = 0.0; run_gb = 0.0
    if ledger.exists():
        for l in open(ledger): r = json.loads(l); done_creators.add(r["uploader"]); pushed_gb += r["gb"]
    existing = {}
    for repo in ("aoxo/t2a-mommy", "aoxo/t2a-daddy"):
        existing[repo] = {f.split("/")[0].lower() for f in api.list_repo_files(repo, repo_type="dataset") if "/" in f}
    plan = [json.loads(l) for l in open(a.plan)]
    if a.only_repo: plan = [p for p in plan if p["repo"] == a.only_repo]
    log(f"plan {len(plan)} creators, {len(done_creators)} done, {pushed_gb:.1f} GB pushed so far")
    session = dl.make_session()
    for p in plan:
        up, repo = p["uploader"], p["repo"]
        if up in done_creators or up.lower() in existing.get(repo, set()): continue
        if run_gb >= a.max_gb: log("byte budget reached"); break
        try:
            html = dl.get_profile(session, up); pages = dl.extract_audio_pages(html, up)[: max(p["take_files"], a.cap_files)]
            # a deleted profile still leaves posts reachable from the search index; most 404, some still serve audio
            if not pages and p.get("urls"): pages = p["urls"][: a.cap_files]; log(f"{up}: profile empty, trying {len(pages)} indexed posts")
        except Exception as e: log(f"{up}: profile failed {type(e).__name__}"); continue
        cdir = a.work / dl.safe_filename(up); cdir.mkdir(exist_ok=True); ops = []; n_files = 0; gb = 0.0; skipped_titles = 0; full = False
        def flush():
            nonlocal ops
            if not ops: return
            for i in range(4):
                try: api.create_commit(repo_id=repo, repo_type="dataset", operations=ops, commit_message=f"expansion: {up} (+{len(ops)} files)"); break
                except Exception as e:
                    log(f"{up}: commit retry {i}: {str(e)[:100]}"); time.sleep(30 * (i + 1))
            else:   # never delete files the hub did not take (e.g. storage quota): stop with them on disk
                log(f"{up}: commit failed 4 times; stopping with {len(ops)} files kept in {a.work}"); raise SystemExit(2)
            for op in ops:
                try: os.remove(op.path_or_fileobj)
                except Exception: pass
            ops = []
        for page in pages:
            if shutil.disk_usage(a.work).free / 1e9 < a.min_free_gb:
                flush()   # committing frees our own files; if the drive is still short, something else filled it
                if shutil.disk_usage(a.work).free / 1e9 < a.min_free_gb: full = True; break
            # a post's URL carries its title: never fetch one that puts minors or age play in a sexual scene
            if blocked_title(page.rstrip("/").split("/")[-1].replace("-", " ")):
                skipped_titles += 1; continue
            try:
                media = dl.get_media_url(session, page)
                if not media: continue
                fname = dl.audio_filename(media); out = cdir / fname
                if out.exists(): continue
                r = session.get(media, stream=True, timeout=120); r.raise_for_status()
                with open(out, "wb") as f:
                    for chunk in r.iter_content(1 << 20): f.write(chunk)
                sz = out.stat().st_size
                if sz < 200_000: out.unlink(); continue
                ops.append(CommitOperationAdd(path_in_repo=f"{dl.safe_filename(up)}/{fname}", path_or_fileobj=str(out))); n_files += 1; gb += sz / 1e9
                if len(ops) >= a.batch_files: flush()
            except Exception as e: log(f"{up}: {type(e).__name__} on {page[-50:]}")
        flush(); shutil.rmtree(cdir, ignore_errors=True); pushed_gb += gb; run_gb += gb
        with open(ledger, "a") as f: f.write(json.dumps({"uploader": up, "repo": repo, "files": n_files, "gb": round(gb, 3), "ts": time.strftime("%F %T")}) + "\n")
        log(f"{up} -> {repo.split('/')[-1]}: {n_files} files, {gb:.2f} GB (total {pushed_gb:.1f} GB)"
            + (f"; {skipped_titles} posts skipped by the content filter" if skipped_titles else ""))
        if full: log(f"drive below {a.min_free_gb} GB free: stopping"); break
    log("ACQUIRE_DONE")
if __name__ == "__main__": main()
