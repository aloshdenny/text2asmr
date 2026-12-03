#!/usr/bin/env python3
"""Drop stems that have speech in them: Silero VAD over each stem, the same rule stem_inventory.py uses for pool stems.

stem_open_manifest.py trusts the source labels, and AudioSet labels in particular leave speech out when it isn't the point
of the clip. Rows whose total speech time is over --max-speech-s are dropped, except mouth and breath sounds (VAD hears
moans and breaths as speech): those are kept and flagged with vad_speech_s. Missing or unreadable files are dropped too.

  python stem_vad_filter.py D:/t2a/stems/stems_open.jsonl --out D:/t2a/stems/stems_open_vad.jsonl --split train
"""
from __future__ import annotations
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

MOUTH = {"breathing", "kissing", "oral sounds", "moaning"}
MOUTH_LEAVES = {"gagging_oral_sex", "*"}  # mouth sounds whose legacy label is "something else"; "*" = mined speech gaps,
                                          # whose leaf Gemini decides (it rejects any voice, so moans are not lost to VAD)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="train", help="keep only rows of this split ('' keeps all)")
    ap.add_argument("--max-speech-s", type=float, default=0.3)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from scipy.signal import resample_poly
    from silero_vad import load_silero_vad, get_speech_timestamps
    from stem_mixer import load_audio
    torch.set_num_threads(4)
    vad = load_silero_vad()
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    if a.split: rows = [r for r in rows if r.get("split") == a.split]
    done: dict[str, float | None] = {}     # one VAD pass per file (a clip can feed two leaves)
    st = Counter(); t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            p = r["path"]
            if p not in done:
                try:
                    y = load_audio(p, 48000)
                    ts = get_speech_timestamps(torch.from_numpy(resample_poly(y, 1, 3).astype(np.float32)), vad, sampling_rate=16000)
                    done[p] = round(sum(t["end"] - t["start"] for t in ts) / 16000, 2)
                except Exception:
                    done[p] = None
            s = done[p]
            if s is None: st["unreadable"] += 1; continue
            r["vad_speech_s"] = s
            if s > a.max_speech_s and r["legacy"] not in MOUTH and r.get("leaf") not in MOUTH_LEAVES:
                st[f"speech:{r['licence']}"] += 1; st[f"speech_leaf:{r.get('leaf')}"] += 1; continue
            fh.write(json.dumps(r) + "\n"); st[f"kept:{r['licence']}"] += 1
            if i % 1000 == 0: print(f"{i}/{len(rows)} {time.time() - t0:.0f}s {dict(st)}", flush=True)
    print("DONE", dict(st), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
