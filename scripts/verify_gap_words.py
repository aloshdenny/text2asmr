#!/usr/bin/env python3
"""Word check for the gaps tag_yt_whisper_gaps.py --no-verify judged as speech: faster-whisper (turbo) over each gap with
2 s of context each side; the words whose middle falls inside the gap (trimmed 0.25 s each end) go to "inside". Only
then does build_yt_whisper_windows.py drop a window for a speech verdict (Gemini calls breathy residue whispering).
Runs where a CUDA card is (the laptop's 3050): writes gap_words.jsonl {"uid", "inside"}, resumable.

  python verify_gap_words.py --labels gap_labels.jsonl --audio work/audio work_mac/audio all_audio --out gap_words.jsonl --fw-model fw_turbo
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

SPEECH = ("whispering", "normal speech", "soft_speech", "normal_speech", "singing_soft")   # legacy + ontology v2 speech leaves
PROMPT = "Hi, everyone. Welcome back! Tonight, I thought we could just relax, and I'll whisper you a little story."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--audio", type=Path, nargs="+", required=True, help="folders holding <id>.m4a (searched in order)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fw-model", default="large-v3-turbo")
    ap.add_argument("--compute-type", default="int8_float16")
    ap.add_argument("--trim", type=float, default=0.25)
    a = ap.parse_args()
    if os.name == "nt":
        for d in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
            os.add_dll_directory(str(d)); os.environ["PATH"] = f"{d};{os.environ['PATH']}"
    from faster_whisper import WhisperModel
    fw = WhisperModel(a.fw_model, device="cuda", compute_type=a.compute_type)
    done = {json.loads(l)["uid"] for l in a.out.open(encoding="utf-8")} if a.out.exists() else set()
    files = [a.labels] + [f for f in [a.labels.with_name("gap_labels_v2.jsonl")] if f.exists() and f != a.labels]
    todo, queued = [], set()
    for f in files:                                  # legacy labels and the ontology-v2 retag: same gap uids
        for r in map(json.loads, f.open(encoding="utf-8")):
            if r.get("label") in SPEECH and "inside" not in r and r["uid"] not in done and r["uid"] not in queued:
                todo.append(r); queued.add(r["uid"])
    print(f"{len(todo)} speech verdicts to check", flush=True)
    with a.out.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(todo, 1):
            src, ms = r["uid"].rsplit("_", 1); g0 = int(ms) / 1000; g1 = g0 + r["dur"]
            path = next((d / src for d in a.audio if (d / src).exists()), None)
            if path is None: continue
            t0 = max(0.0, g0 - 2.0)
            y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{g1 - t0 + 2.0:.3f}", "-i", str(path),
                                              "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
            segs, _ = fw.transcribe(y, language="en", word_timestamps=True, initial_prompt=PROMPT, vad_filter=False)
            inside = [w.word.strip() for s in segs for w in (s.words or []) if g0 + a.trim <= t0 + (w.start + w.end) / 2 <= g1 - a.trim]
            fh.write(json.dumps({"uid": r["uid"], "inside": inside}) + "\n"); fh.flush()
            if i % 500 == 0: print(f"  {i}/{len(todo)}", flush=True)
    print("VERIFY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
