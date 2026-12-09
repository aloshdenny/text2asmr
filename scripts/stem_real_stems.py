#!/usr/bin/env python3
"""Idea 2: real pseudo-labelled 10 s windows -> stems for the StemMixer, so real room sound is remixed under voices.

A window qualifies when exactly one physical legacy label is positive and every voice/mouth label is an unmasked negative
(rows_v86_gap.jsonl). A voice screen with a trained checkpoint then drops windows where it hears speech the labellers missed.
Held-out recordings (human_val/test kinds, MixBench exclude list) never enter; at most CAP_REC windows per recording and
CAP_LABEL per label.   python stem_real_stems.py <screen checkpoint dir>   (research server)"""
import json, sys, random, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from train_clap_v8 import FRAMES, N_FFT, HOP, load_clip, rec_of

PHYS = ["tapping", "scratching", "crinkling", "brushing", "liquid", "spraying", "microphone touching", "sticky",
        "fabric rustling", "paper rustling", "cutting"]
VOICE = ["normal speech", "whispering", "moaning", "breathing", "kissing", "oral sounds"]
OUT = Path("D:/t2a/mixbench/stems_real.jsonl"); CAP_REC, CAP_LABEL, VOICE_MAX = 12, 600, 0.25


def screen(ckpt, paths):
    import torch
    from transformers import ClapFeatureExtractor, ClapModel
    dev = "cuda"
    fe = ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")
    fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T).to(dev); win = torch.hann_window(N_FFT, periodic=True, device=dev)
    m = ClapModel.from_pretrained(ckpt).to(dev).eval(); h = torch.load(Path(ckpt) / "head.pt", map_location="cpu"); w, b = h["weight"].numpy(), h["bias"].numpy()
    E = []
    for i in range(0, len(paths), 32):
        x = np.stack([load_clip(p) for p in paths[i:i + 32]]); x = torch.from_numpy(x).to(dev)
        with torch.no_grad():
            s = torch.stft(x, N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
            mel = torch.einsum("mf,bft->btm", fb, s.real ** 2 + s.imag ** 2)
            mel = (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, :FRAMES, :]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = m.get_audio_features(input_features=mel.unsqueeze(1), is_longer=torch.zeros(len(x), 1, dtype=torch.bool, device=dev))
        E.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return 1 / (1 + np.exp(-(np.concatenate(E) * 10.0 @ w.T + b)))


def main(ckpt):
    ix = {c: i for i, c in enumerate(LABELS)}
    exclude = set(Path("D:/t2a/mixbench/exclude_recs.txt").read_text().split())
    rows = [json.loads(l) for l in open("D:/t2a/exp_fp/rows_v86_gap.jsonl", encoding="utf-8")]
    held = {rec_of(r["uid"]) for r in rows if r["kind"] in ("human_val", "human_test")}
    cand, seen = [], set()
    for r in rows:
        if r["kind"] in ("human_val", "human_test") or r["uid"] in seen: continue
        y, m = r["y"], r["m"]
        pos = [c for c in LABELS if y[ix[c]] > 0.5 and m[ix[c]] > 0]
        if len(pos) != 1 or pos[0] not in PHYS: continue
        if not all(m[ix[c]] > 0 and y[ix[c]] <= 0.5 for c in VOICE): continue
        rec = rec_of(r["uid"])
        if rec in held or rec in exclude or not Path(r["path"]).exists(): continue
        seen.add(r["uid"]); cand.append((r, pos[0], rec))
    print("candidates", len(cand), flush=True)
    P = screen(ckpt, [c[0]["path"] for c in cand])
    vi = [ix[c] for c in VOICE]; keep = []
    for (r, lab, rec), p in zip(cand, P):
        if p[vi].max() <= VOICE_MAX: keep.append((r, lab, rec))
    print("after voice screen", len(keep), flush=True)
    rnd = random.Random(0); rnd.shuffle(keep)
    per_rec, per_lab, out = collections.Counter(), collections.Counter(), []
    keep.sort(key=lambda t: t[0]["kind"] != "human_train")      # human-labelled windows first
    for r, lab, rec in keep:
        if per_rec[rec] >= CAP_REC or per_lab[lab] >= CAP_LABEL: continue
        per_rec[rec] += 1; per_lab[lab] += 1
        out.append({"uid": r["uid"], "path": r["path"], "leaf": lab, "legacy": lab, "rec": rec, "src": "real-" + r["kind"],
                    "licence": "creator permission (user-stated)", "split": "train", "start_ms": 0, "end_ms": 10000,
                    "dur_ms": 10000, "vad_speech_s": 0.0})
    OUT.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print("STEMS", len(out), "recs", len({r["rec"] for r in out}), dict(per_lab), collections.Counter(r["src"] for r in out), flush=True)


if __name__ == "__main__": main(sys.argv[1])
