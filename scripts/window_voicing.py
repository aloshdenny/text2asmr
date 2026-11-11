#!/usr/bin/env python3
"""Voiced share (whisper_voicing.py, pyin) of every window in a clean_speech_v2.py manifest, precomputed on a many-core
machine: pyin's Viterbi pass is single-threaded and was the whole cost of cleaning on Colab's 2 vCPUs (GPU idle).
clean_speech_v2.py --voiced-file reads the result instead of computing it. One process per recording, resumable.

  python window_voicing.py --manifest ~/t2a_local/whisper/windows.jsonl --audio ~/t2a_local/whisper/audio \\
      --out ~/t2a_local/whisper/voiced.jsonl --workers 8
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from whisper_voicing import SR, decode, voiced_share


def one(path: str, wins: list[tuple[str, float, float]]) -> list[dict]:
    y = decode(path)                                    # whole recording at 8 kHz, once
    return [{"uid": u, "voiced": round(float(voiced_share(y[int(s * SR): int(e * SR)], SR)), 3)} for u, s, e in wins]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    done = {json.loads(l)["uid"] for l in a.out.open()} if a.out.exists() else set()
    by = defaultdict(list)
    for l in a.manifest.open():
        w = json.loads(l)
        if w["uid"] not in done and (a.audio / w["source"]).exists(): by[w["source"]].append((w["uid"], w["start"], w["end"]))
    print(f"{sum(map(len, by.values()))} windows in {len(by)} recordings to score", flush=True)
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("a") as fh:
        futs = {pool.submit(one, str(a.audio / s), ws): s for s, ws in by.items()}
        for i, f in enumerate(as_completed(futs), 1):
            try: rows = f.result()
            except Exception as e: print(f"  {futs[f]}: {e}", flush=True); continue
            fh.write("".join(json.dumps(r) + "\n" for r in rows)); fh.flush()
            if i % 10 == 0: print(f"  {i}/{len(by)} recordings", flush=True)
    print("VOICED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
