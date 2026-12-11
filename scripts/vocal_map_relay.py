#!/usr/bin/env python3
"""Run vocal_map.py on a GPU box that holds no Hub token: this machine downloads recordings in batches, ships each batch
over ssh, runs vocal_map.py --files on it there, and deletes it on both ends. The next batch downloads while the
current one is mapped. Results stay on the GPU box (<remote>/vm_out) and are copied back after every batch.

  python vocal_map_relay.py --list breadth3.tsv --host $BOX --remote alosh/t2a --local ~/t2a_local/vocal_map
list rows: "repo<TAB>path". Rows already in the results (matched on repo/path) are skipped, so a rerun resumes."""
from __future__ import annotations
import argparse, json, queue, shutil, subprocess, threading, time
from pathlib import Path
from huggingface_hub import hf_hub_download


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sh(host, cmd, timeout=7200):
    for i in range(5):
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30", host, cmd], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 255: return r
        time.sleep(30 * (i + 1))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", type=Path, required=True); ap.add_argument("--host", required=True)
    ap.add_argument("--remote", default="alosh/t2a"); ap.add_argument("--local", type=Path, required=True); ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--min-remote-free-gb", type=float, default=4.0)
    a = ap.parse_args(); a.local.mkdir(parents=True, exist_ok=True); res = a.local / "vocal_map_results.jsonl"
    done = set()
    if res.exists():
        for l in open(res):
            try: d = json.loads(l); done.add(d["repo"] + "\t" + d["path"])
            except Exception: pass
    items = [l.rstrip("\n") for l in open(a.list) if l.strip() and l.rstrip("\n") not in done]
    log(f"{len(items)} recordings to map ({len(done)} done)")
    q: queue.Queue = queue.Queue(2); stage = a.local / "relay_stage"; stage.mkdir(exist_ok=True)

    def downloader():
        for b in range(0, len(items), a.batch):
            bdir = stage / f"b{b // a.batch:05d}"; bdir.mkdir(exist_ok=True); got = []
            for it in items[b: b + a.batch]:
                repo, path = it.split("\t")[:2]
                for i in range(4):
                    try: hf_hub_download(repo, path, repo_type="dataset", local_dir=str(bdir / repo.replace("/", "__"))); got.append(it); break
                    except Exception as e:
                        if i == 3: log(f"download failed {path}: {type(e).__name__}")
                        time.sleep(15 * (i + 1))
            shutil.rmtree(bdir / ".cache", ignore_errors=True)
            for c in bdir.glob("*/.cache"): shutil.rmtree(c, ignore_errors=True)
            q.put((bdir, got))
        q.put(None)
    threading.Thread(target=downloader, daemon=True).start()
    n = 0; t0 = time.time()
    while (job := q.get()) is not None:
        bdir, got = job
        if not got: shutil.rmtree(bdir, ignore_errors=True); continue
        while True:
            r = sh(a.host, "df --output=avail -B1G ~ | tail -1")
            try: free = float(r.stdout.strip())
            except ValueError: free = 0
            if free >= a.min_remote_free_gb: break
            log(f"remote has {free} GB free; waiting"); time.sleep(600)
        rb = f"{a.remote}/vm_in/{bdir.name}"
        subprocess.run(["rsync", "-a", "--exclude", ".cache", f"{bdir}/", f"{a.host}:{rb}/"], check=True)
        shutil.rmtree(bdir, ignore_errors=True)
        cmd = (f"cd ~/{a.remote} && find vm_in/{bdir.name} -type f ! -name '*.lock' ! -name '*.metadata' -print0 | xargs -0 venv/bin/python code/scripts/vocal_map.py "
               f"--out vm_out --files > logs/vm_{bdir.name}.log 2>&1; echo $?; rm -rf vm_in/{bdir.name}")
        r = sh(a.host, cmd)
        # pull the results back and rewrite local paths to repo/path
        tmp = a.local / "remote_results.jsonl"
        subprocess.run(["rsync", "-a", f"{a.host}:{a.remote}/vm_out/vocal_map.0of1.jsonl", str(tmp)], check=False)
        if tmp.exists():
            seen = set()
            if res.exists():
                for l in open(res):
                    try: d = json.loads(l); seen.add(d["repo"] + "\t" + d["path"])
                    except Exception: pass
            with open(res, "a") as fo:
                for l in open(tmp):
                    try: d = json.loads(l)
                    except Exception: continue
                    parts = d["path"].split("/")                 # vm_in/bNNNNN/<owner__name>/<creator>/<file>
                    if len(parts) < 5 or not parts[0] == "vm_in": continue
                    d["repo"] = parts[2].replace("__", "/"); d["path"] = "/".join(parts[3:])
                    k = d["repo"] + "\t" + d["path"]
                    if k in seen: continue
                    seen.add(k); fo.write(json.dumps(d, ensure_ascii=False) + "\n")
        n += len(got)
        log(f"{bdir.name}: {len(got)} mapped (exit {r.stdout.strip()[-3:]}), {n}/{len(items)} total, {n / max(time.time() - t0, 1) * 3600:.0f} recordings/h")
    log("RELAY_DONE")


if __name__ == "__main__": main()
