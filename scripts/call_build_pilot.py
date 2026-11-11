#!/usr/bin/env python3
"""Phone-call pilot data for a full-duplex model (Moshi, kyutai-labs/moshi-finetune): real two-person conversations
(Seamless Interaction, naturalistic, friends / partners; one wav + word-timed transcript per participant), with one
side kept as the human CALLER and the other side's actual words re-voiced in ONE companion voice (Chatterbox T3 +
the T2A v2-edges adapter, Chatterbox's built-in voice: no real person's voice is cloned), each utterance placed at its
original start time and time-fitted to its slot, so real turn-taking, overlaps and backchannels survive.

Out (moshi-finetune layout): <out>/wav/<pair>.wav stereo 24 kHz (left = companion = the model, right = caller),
<out>/data.jsonl {"path", "duration"}, <out>/meta/<pair>.json (companion utterances, timing, relationship tag).

  python call_build_pilot.py --keep ~/call/seamless --pairs pilot_pairs.json --out ~/call/pilot --adapter aoxo/text2asmr-t2a-v2-edges
"""
from __future__ import annotations
import argparse, json, random, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

SR = 24000


def utterances(words: list[dict], gap: float = 0.5) -> list[dict]:
    """Split a participant's word stream into utterances at pauses >= gap s."""
    out, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] >= gap:
            out.append(cur); cur = []
        cur.append(w)
    if cur: out.append(cur)
    return [{"start": u[0]["start"], "end": u[-1]["end"], "text": " ".join(w["word"] for w in u).strip()} for u in out]


def load_mono(path: Path, t0: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(path)] + (["-t", f"{dur:.3f}"] if dur else []) + ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.float32)


def tempo(y: np.ndarray, factor: float) -> np.ndarray:
    """ffmpeg atempo (pitch kept): factor > 1 = faster / shorter."""
    with tempfile.TemporaryDirectory() as d:
        i, o = Path(d) / "i.f32", Path(d) / "o.f32"
        i.write_bytes(y.astype(np.float32).tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(i), "-filter:a", f"atempo={factor:.4f}",
                        "-f", "f32le", str(o)], check=True)
        return np.frombuffer(o.read_bytes(), np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=Path, required=True); ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--adapter", default="aoxo/text2asmr-t2a-v2-edges")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--min-fit", type=float, default=0.85); ap.add_argument("--max-fit", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d in ("wav", "meta"): (a.out / d).mkdir(parents=True, exist_ok=True)
    import torch
    from chatterbox.tts import ChatterboxTTS
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tts = ChatterboxTTS.from_pretrained(dev)
    ad = a.adapter if Path(a.adapter).expanduser().is_dir() else snapshot_download(a.adapter, repo_type="model")
    tts.t3.tfmr = PeftModel.from_pretrained(tts.t3.tfmr, str(Path(ad).expanduser())).eval()
    rng = random.Random(a.seed)
    pairs = json.loads(a.pairs.read_text())["pairs"]
    if a.limit: pairs = pairs[: a.limit]
    done = {json.loads(l)["path"] for l in (a.out / "data.jsonl").open()} if (a.out / "data.jsonl").exists() else set()
    for p in pairs:
        rel = f"wav/{p['key']}.wav"
        if rel in done: continue
        files = [a.keep / f for f in p["files"]]
        if not all((f.with_suffix(".wav")).exists() and f.with_suffix(".json").exists() for f in files): continue
        comp, caller = rng.sample(files, 2)
        words = [w for seg in json.loads(comp.with_suffix(".json").read_text())["metadata:transcript"] for w in seg["words"]]
        utts = [u for u in utterances(words) if u["text"]]
        callwav = load_mono(caller.with_suffix(".wav"))
        L = len(callwav); left = np.zeros(L + 10 * SR, np.float32); cursor = 0
        meta = []
        for u in utts:
            with torch.no_grad():
                y = tts.generate(u["text"], exaggeration=0.5, cfg_weight=0.5).squeeze(0).cpu().numpy()   # built-in voice
            y = y / max(1e-6, np.abs(y).max()) * 0.5
            slot = max(0.25, u["end"] - u["start"]); fit = len(y) / SR / slot
            f = min(a.max_fit, max(a.min_fit, fit))
            if abs(f - 1) > 0.05: y = tempo(y, f)
            st = max(int(u["start"] * SR), cursor)
            if st + len(y) > len(left): left = np.pad(left, (0, st + len(y) - len(left)))
            left[st:st + len(y)] += y; cursor = st + len(y)
            meta.append({**u, "placed": round(st / SR, 3), "dur": round(len(y) / SR, 3), "fit": round(fit, 2)})
        n = max(L, cursor)
        stereo = np.stack([left[:n], np.pad(callwav, (0, n - L))], 1)
        import soundfile as sf
        sf.write(a.out / rel, stereo, SR, subtype="PCM_16")
        (a.out / "meta" / f"{p['key']}.json").write_text(json.dumps({"rel": p["rel"], "companion": comp.name, "caller": caller.name, "utterances": meta}))
        with (a.out / "data.jsonl").open("a") as fh: fh.write(json.dumps({"path": rel, "duration": round(n / SR, 2)}) + "\n")
        print(f"{p['key']} ({p['rel']}): {len(utts)} companion utterances, {n / SR / 60:.1f} min, "
              f"mean fit {np.mean([m['fit'] for m in meta]):.2f}, drift {max(0, cursor / SR - (utts[-1]['end'] if utts else 0)):.1f} s", flush=True)
    print("BUILD_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
