#!/usr/bin/env python3
"""Score one checkpoint on MixBench (see stem_mixbench.py): writes D:/t2a/mixbench/preds/<name>.npz with 'multi' and 'single' (n, 20) probabilities.
  python stem_mixbench_eval.py <name> <checkpoint dir>"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_clap_v8 import FRAMES, N_FFT, HOP

B = Path("D:/t2a/mixbench"); (B / "preds").mkdir(exist_ok=True)


def main(name, ckpt):
    import torch
    from transformers import ClapFeatureExtractor, ClapModel
    dev = "cuda"
    fe = ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")
    fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T).to(dev); win = torch.hann_window(N_FFT, periodic=True, device=dev)
    m = ClapModel.from_pretrained(ckpt).to(dev).eval(); h = torch.load(Path(ckpt) / "head.pt", map_location="cpu"); w, b = h["weight"].numpy(), h["bias"].numpy()
    out = {}
    for part in ("multi", "single"):
        rows = [json.loads(l) for l in open(B / f"{part}.jsonl", encoding="utf-8")]; E = []
        for i in range(0, len(rows), 32):
            x = torch.from_numpy(np.stack([sf.read(r["path"], dtype="float32")[0] for r in rows[i:i + 32]])).to(dev)
            with torch.no_grad():
                s = torch.stft(x, N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
                mel = torch.einsum("mf,bft->btm", fb, s.real ** 2 + s.imag ** 2)
                mel = (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, :FRAMES, :]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = m.get_audio_features(input_features=mel.unsqueeze(1), is_longer=torch.zeros(len(x), 1, dtype=torch.bool, device=dev))
            E.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        out[part] = 1 / (1 + np.exp(-(np.concatenate(E) * 10.0 @ w.T + b)))
    np.savez(B / "preds" / f"{name}.npz", **out); print(f"[{time.strftime('%H:%M:%S')}] mixbench scored {name}", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
