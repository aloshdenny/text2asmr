#!/usr/bin/env python3
"""Word alignments for moshi-finetune: faster-whisper over the LEFT (model) channel of each stereo call wav, written
next to it as <name>.json = {"alignments": [[word, [start, end], "SPEAKER_MAIN"], ...]} (annotate.py's schema).
The companion text is known, but the re-voiced audio was time-fitted and pushed, so the timing is measured, not guessed.

  python call_align.py --data ~/call/pilot/data.jsonl
"""
from __future__ import annotations
import argparse, json, os, glob, subprocess
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--model", default="large-v3-turbo")
    a = ap.parse_args()
    import nvidia
    os.environ["LD_LIBRARY_PATH"] = ":".join(glob.glob(os.path.join(os.path.dirname(nvidia.__path__[0]), "nvidia", "*", "lib"))) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    from faster_whisper import WhisperModel
    fw = WhisperModel(a.model, device="cuda", compute_type="float16")
    root = a.data.parent
    for r in map(json.loads, a.data.open()):
        wav = root / r["path"]; out = wav.with_suffix(".json")
        if out.exists(): continue
        y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-af", "pan=mono|c0=c0", "-ar", "16000", "-f", "f32le", "-"],
                                         capture_output=True).stdout, np.float32)
        segs, _ = fw.transcribe(y, language="en", word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
        al = [[w.word.strip(), [round(w.start, 3), round(w.end, 3)], "SPEAKER_MAIN"] for s in segs for w in (s.words or []) if w.word.strip() and w.end > w.start]
        tmp = out.with_suffix(".json.tmp"); tmp.write_text(json.dumps({"alignments": al})); tmp.rename(out)
        print(f"{wav.name}: {len(al)} words", flush=True)
    print("ALIGN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
