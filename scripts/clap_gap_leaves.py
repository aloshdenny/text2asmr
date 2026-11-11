#!/usr/bin/env python3
"""CLAP v9 leaf-head scores for the whisper-video gaps, next to Gemini's ontology-v2 labels (tag_yt_whisper_gaps.py
--menu v2), so the two can be fused (fuse_gap_tags.py). Same window Gemini hears: the gap cut --trim inside each end,
48 kHz mono, tiled to 10 s, the v9 trainer's log-mel front end, leaf head sigmoid. One output row per gap and
checkpoint: {"uid", "ckpt", "top": [[leaf, p], ...5]}; resumable; --follow re-reads the labels file every 10 min.

  python clap_gap_leaves.py --labels ~/w/gap_labels_v2.jsonl --audio ~/w/audio --out ~/w/gap_clap.jsonl \\
      --ckpt v9base=~/ckpt/v9_base_ckpt/best --ckpt v9s=~/ckpt/v9_speech_ckpt/best
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR, MAX_S, FRAMES, MELS, N_FFT, HOP = 48000, 480000, 1001, 64, 1024, 480     # train_clap_v8 / v9


def cut48(src: Path, t0: float, dur: float) -> np.ndarray | None:
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(src), "-ac", "1",
                                      "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    if y.size < SR // 10: return None
    y = y[:MAX_S]
    return np.pad(np.tile(y, MAX_S // y.size), (0, MAX_S % y.size)) if y.size < MAX_S else y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True); ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="name=dir with model.safetensors, leaf_head.pt, v9_meta.json")
    ap.add_argument("--trim", type=float, default=0.25); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--follow", action="store_true")
    a = ap.parse_args()
    import torch
    from transformers import ClapFeatureExtractor, ClapModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")
    fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T).to(dev)
    win = torch.hann_window(N_FFT, periodic=True, device=dev)

    def mels(x):
        spec = torch.stft(x, N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
        mel = torch.einsum("mf,bft->btm", fb, spec.real ** 2 + spec.imag ** 2)
        return (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, :FRAMES, :]

    models = []
    for spec in a.ckpt:
        name, d = spec.split("=", 1); d = Path(d).expanduser()
        meta = json.loads((d / "v9_meta.json").read_text())
        m = ClapModel.from_pretrained(str(d)).to(dev).eval()
        head = torch.nn.Linear(m.config.projection_dim, len(meta["leaves"])).to(dev)
        head.load_state_dict(torch.load(d / "leaf_head.pt", map_location=dev))
        models.append((name, m, head, meta["leaves"]))
    print(f"{dev}: {[n for n, *_ in models]}, {len(models[0][3])} leaves", flush=True)
    done = {(json.loads(l)["uid"], json.loads(l)["ckpt"]) for l in a.out.open()} if a.out.exists() else set()
    names = [n for n, *_ in models]
    pool = ThreadPoolExecutor(8)

    @torch.no_grad()
    def score(batch):
        xs = [x for _, x in batch]
        m_ = mels(torch.from_numpy(np.stack(xs)).to(dev))
        rows = []
        for name, m, head, leaves in models:
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                e = m.get_audio_features(input_features=m_.unsqueeze(1), is_longer=torch.zeros(len(xs), 1, dtype=torch.bool, device=dev))
            p = torch.sigmoid(head(torch.nn.functional.normalize(e.float(), dim=-1) * 10.0)).cpu().numpy()
            for (uid, _), pr in zip(batch, p):
                top = np.argsort(-pr)[:5]
                rows.append({"uid": uid, "ckpt": name, "top": [[leaves[j], round(float(pr[j]), 4)] for j in top]})
        return rows

    while True:
        todo = []
        for l in a.labels.open():
            r = json.loads(l); uid = r["uid"]
            if all((uid, n) in done for n in names): continue
            src, ms = uid.rsplit("_", 1); g0 = int(ms) / 1000
            if (a.audio / src).exists(): todo.append((uid, a.audio / src, g0 + a.trim, r["dur"] - 2 * a.trim))
        print(f"[{time.strftime('%T')}] {len(todo)} gaps to score", flush=True)
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            xs = list(pool.map(lambda t: cut48(t[1], t[2], max(0.3, t[3])), chunk))
            batch = [(t[0], x) for t, x in zip(chunk, xs) if x is not None]
            if not batch: continue
            rows = score(batch)
            with a.out.open("a") as fh: fh.write("".join(json.dumps(r) + "\n" for r in rows))
            done |= {(r["uid"], r["ckpt"]) for r in rows}
            if (i // a.batch) % 50 == 0: print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
        if not a.follow: break
        time.sleep(600)
    print("CLAP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
