#!/usr/bin/env python3
"""Pod side: remove this pod when it sits idle or runs too long, so it never bills unattended.

Idle = no ingest / finalize / train / upload / setup process running AND /workspace/KEEPALIVE untouched
for IDLE_MIN minutes (every ssh command from the Mac touches it). Hard stop after MAX_HOURS regardless.
Credentials come from the container's own environment (/proc/1/environ: RUNPOD_API_KEY, RUNPOD_POD_ID)."""
import json, os, subprocess, time, urllib.request
from pathlib import Path

IDLE_MIN = float(os.environ.get("T2A_IDLE_MIN", 25))
MAX_HOURS = float(os.environ.get("T2A_MAX_HOURS", 9))
env = dict(x.split("=", 1) for x in Path("/proc/1/environ").read_text().split("\0") if "=" in x)
POD, KEY = env.get("RUNPOD_POD_ID", ""), env.get("RUNPOD_API_KEY", "")
T0 = time.time()


def say(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def busy() -> bool:
    out = subprocess.run(["pgrep", "-f", "run_all.sh|screen_deepasmr.py|ingest_deepasmr.py|finalize_deepasmr.py|train_t3_v2.py|upload_v9|setup.sh|uv pip"], capture_output=True, text=True).stdout
    return bool(out.strip())


def remove() -> None:
    r = subprocess.run(["runpodctl", "remove", "pod", POD], capture_output=True, text=True,
                       env={**os.environ, "RUNPOD_API_KEY": KEY})
    say(f"runpodctl remove: {r.returncode} {r.stdout[-200:]} {r.stderr[-200:]}")
    if r.returncode == 0: return
    q = {"query": f'mutation {{ podTerminate(input: {{podId: "{POD}"}}) }}'}
    req = urllib.request.Request("https://api.runpod.io/graphql?api_key=" + KEY, data=json.dumps(q).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "curl/8"})
    try: say(f"graphql terminate: {urllib.request.urlopen(req, timeout=30).read()[:200]}")
    except Exception as e: say(f"graphql terminate failed: {e!r}")


say(f"watchdog on pod {POD}: idle {IDLE_MIN} min, max {MAX_HOURS} h")
while True:
    time.sleep(30)
    ka = Path("/workspace/KEEPALIVE")
    idle = (time.time() - ka.stat().st_mtime) / 60 if ka.exists() else 1e9
    if time.time() - T0 > MAX_HOURS * 3600: say("max runtime reached"); remove(); break
    if not busy() and idle > IDLE_MIN: say(f"idle {idle:.0f} min"); remove(); break
