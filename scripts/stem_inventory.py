#!/usr/bin/env python3
"""Stem inventory: which pool clips hold ONE sound and no voice, per ontology-v2 leaf.

A stem is a clip that holds one sound source and no speech, so it can be laid into a synthetic mix with exactly known
labels (stem_mixer.py). Pool clips are 6 s windows that were never recorded as stems, so they are picked in three steps:

  1. labels: one sound label and nothing else.
     - people: at least --min-people people heard it (share >= 0.5, every one of them if --strict); nobody ticked
       whispering, normal speech or any other sound ("silence / room tone" is allowed);
     - fused (no people): fused P >= --fused-pos for one sound label, every other label <= --fused-neg, speech <= --fused-speech.
     - freesound pool (no people, not fused): the uploader's own category (pool.jsonl "label", from the search it was found
       by) is the sound; rejected when CLAP v8 (clap8.jsonl) hears another sound >= --fs-other or speech >= --fs-speech.
       Its train_exclude.txt is honoured.
  2. voice detector: Silero VAD over the whole clip finds no speech (the total speech time is at most --max-speech-s).
     Mouth and breath stems (kissing, oral sounds, breathing, moaning) are kept even when VAD fires, but they are
     flagged with vad_speech_s, because VAD often hears a moan or breath as speech.
  3. leaf: the v9s leaf head picks the leaf among the leaves that roll up to that legacy label (leaf_p = its sigmoid).

Each stem also gets its active region: the frames within 20 dB of the clip's loudest 50 ms (stem_mixer.py turns that into
spans). Held-out recordings (split val/test, the same hash as train_clap_v8.py) and blocked clips are counted but never
written as usable stems. Licence class: freesound clips carry their own licence (pool_freesound/pool.jsonl); soundgasm and
YouTube clips are creators' recordings ("creator, no consent").

  python stem_inventory.py --out D:/t2a/stems   (writes stems_pool.jsonl, voices_pool.jsonl, inventory_pool.json)
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from train_clap_v8 import load_clip, rec_of, safe, split_of, SR

SOUND = ["breathing", "kissing", "oral sounds", "moaning", "tapping", "scratching", "crinkling", "brushing", "liquid",
         "spraying", "microphone touching", "sticky", "fabric rustling", "paper rustling", "cutting", "background music"]
SPEECH = ["whispering", "normal speech"]
MOUTH = {"breathing", "kissing", "oral sounds", "moaning"}
OK_EXTRA = {"silence / room tone"}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def human_shares(files: list[Path], dropped) -> dict[str, tuple[dict, int]]:
    """uid -> ({label: share of the people whose menu offered it}, n people)."""
    old_menu = [l for l in LABELS if l != "spraying"]
    votes: dict = defaultdict(dict)
    for f in files:
        crowd = "crowd" in f.name
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if not r.get("uid") or r.get("skipped") or dropped(r["uid"]): continue
            who = r.get("who") or f.stem
            menu = set(r.get("menu") or (LABELS if crowd or who.startswith("crowd:") else old_menu))
            votes[r["uid"]][who] = (set(r["labels"]), menu)
    out = {}
    for u, ppl in votes.items():
        sh = {}
        for c in LABELS:
            j = [labs for labs, menu in ppl.values() if c in menu]
            if j: sh[c] = sum(c in x for x in j) / len(j)
        out[u] = (sh, len(ppl))
    return out


def active_span(y: np.ndarray, sr: int, floor_db: float = 20.0) -> tuple[int, int, float]:
    """(start_ms, end_ms, active fraction): 50 ms frames within floor_db of the loudest frame."""
    hop = sr // 20; n = max(1, len(y) // hop)
    e = 10 * np.log10(np.array([np.mean(y[i * hop:(i + 1) * hop] ** 2) for i in range(n)]) + 1e-12)
    on = np.flatnonzero(e >= e.max() - floor_db)
    return int(on[0] * 50), int((on[-1] + 1) * 50), float(len(on) / n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="D:/t2a/pool*", help="glob of pool roots (clips under pool_*/clips)")
    ap.add_argument("--fused", type=Path, default=Path("D:/t2a/clap_v9/fused_v86.jsonl"))
    ap.add_argument("--humans", default="D:/t2a/tmp/v84/humans_v86/*.jsonl")
    ap.add_argument("--exclude", nargs="*", default=[f"D:/t2a/fused/{n}" for n in
                    ("blocked_uids.txt", "blocked_recordings.txt", "site_blocked_uids.txt", "broken_clips.txt")])
    ap.add_argument("--freesound", type=Path, default=Path("D:/t2a/pool_freesound/pool.jsonl"))
    ap.add_argument("--leaf-model", type=Path, default=Path("D:/t2a/clap_v9/ft_speech/best"))
    ap.add_argument("--ontology", type=Path, default=Path("D:/t2a/clap_v9/code/ontology_v2.json"))
    ap.add_argument("--min-people", type=int, default=1)
    ap.add_argument("--strict", action="store_true", help="every person heard the sound (default: share >= 0.5)")
    ap.add_argument("--fused-pos", type=float, default=0.9); ap.add_argument("--fused-neg", type=float, default=0.1)
    ap.add_argument("--fused-speech", type=float, default=0.05)
    ap.add_argument("--fs-other", type=float, default=0.7, help="freesound: reject when CLAP v8 hears another sound this sure")
    ap.add_argument("--fs-speech", type=float, default=0.3)
    ap.add_argument("--max-speech-s", type=float, default=0.3)
    ap.add_argument("--no-gpu", action="store_true", help="skip the leaf head (leaf = None)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

    files = {}
    for d in glob.glob(a.pools):
        for f in glob.glob(str(Path(d) / "pool_*" / "clips" / "*.mp3")): files.setdefault(Path(f).stem, f)
    log(f"{len(files)} pool clips")
    drop = {u.strip() for f in a.exclude if Path(f).exists() for u in open(f, encoding="utf-8") if u.strip()}
    dropped = lambda u: u in drop or rec_of(u) in drop
    lic = {}
    if a.freesound.exists():
        for l in open(a.freesound, encoding="utf-8"):
            r = json.loads(l); lic[r["uid"]] = r.get("license", "")
    licence_of = lambda u: (("CC0" if "zero" in lic[u] else "CC-BY" if "/by/" in lic[u] else "CC-BY-NC" if "by-nc" in lic[u] else lic[u] or "freesound ?")
                            if u in lic else "creator, no consent")
    hum = human_shares(sorted(Path(p) for p in glob.glob(a.humans)), dropped)
    fused = {}
    for l in open(a.fused, encoding="utf-8"):
        r = json.loads(l)
        if not dropped(r["uid"]): fused[r["uid"]] = r["probs"]
    log(f"people on {len(hum)} clips, fused on {len(fused)}")
    fs_cls, fs_p = {}, {}
    fsd = a.freesound.parent
    if a.freesound.exists():
        ex = set((fsd / "train_exclude.txt").read_text().split()) if (fsd / "train_exclude.txt").exists() else set()
        for l in open(a.freesound, encoding="utf-8"):
            r = json.loads(l)
            if r["uid"] not in ex and not dropped(r["uid"]): fs_cls[r["uid"]] = r["label"]
        if (fsd / "clap8.jsonl").exists():
            for l in open(fsd / "clap8.jsonl", encoding="utf-8"):
                r = json.loads(l); fs_p[r["uid"]] = r["probs"]
    log(f"freesound pool: {len(fs_cls)} clips, CLAP v8 on {len(fs_p)}")

    stats = defaultdict(Counter); cands, voices = [], []
    for u in set(hum) | set(fused) | (set(fs_cls) - set(hum) - set(fused)):
        f = files.get(safe(u))
        if not f: continue
        sp = split_of(rec_of(u))
        if u in hum:
            sh, n = hum[u]; src = "people"
            pos = [c for c in SOUND if sh.get(c, 0) >= (1.0 if a.strict else 0.5)]
            other = [c for c, v in sh.items() if v > 0 and c not in pos and c not in OK_EXTRA]
            speech = max(sh.get(c, 0) for c in SPEECH)
            if n < a.min_people: continue
            # voice beds: speech that people heard with no physical sound (what --voice-mix already uses)
            if speech >= 0.5 and not any(sh.get(c, 0) >= 0.5 for c in SOUND if c not in MOUTH) and sp == "train":
                voices.append({"uid": u, "path": f, "split": sp, "src": "people", "licence": licence_of(u)})
        elif u in fs_cls:
            c0, p, n, src = fs_cls[u], fs_p.get(u, {}), 0, "freesound"
            pos = [c0] if c0 in SOUND else []
            other = [c for c in SOUND if c != c0 and p.get(c, 0) >= a.fs_other]
            speech = 1.0 if max(p.get(c, 0) for c in SPEECH) >= a.fs_speech else 0.0
        else:
            p = fused[u]; n = 0; src = "fused"
            pos = [c for c in SOUND if p[c] >= a.fused_pos]
            other = [c for c in LABELS if c not in pos and c not in OK_EXTRA and p[c] > a.fused_neg]
            speech = max(p[c] for c in SPEECH)
            if speech >= 0.95 and all(p[c] <= 0.05 for c in SOUND if c not in MOUTH) and sp == "train":
                voices.append({"uid": u, "path": f, "split": sp, "src": "fused", "licence": licence_of(u)})
            speech = 0.0 if speech <= a.fused_speech else 1.0
        if len(pos) != 1: continue
        c = pos[0]
        if other or speech > 0: stats[c][f"{src}_mixed"] += 1; continue
        if src == "freesound": sp = "train"      # never in a people split; train_exclude.txt already applied
        cands.append({"uid": u, "path": f, "legacy": c, "src": src, "n_people": n, "split": sp, "licence": licence_of(u)})
    log(f"{len(cands)} label-clean candidates, {len(voices)} voice beds")

    # 2. voice detector + active region
    from silero_vad import load_silero_vad, get_speech_timestamps
    import torch
    from scipy.signal import resample_poly
    vad = load_silero_vad()
    keep = []
    for i, r in enumerate(cands):
        try: y = load_clip(r["path"])
        except Exception: stats[r["legacy"]]["unreadable"] += 1; continue
        n0 = min(len(y), int(6.0 * SR)) if r["path"].endswith(".mp3") else len(y)   # pool clips are 6 s, tiled to 10 s by load_clip
        y = y[:n0]
        ts = get_speech_timestamps(torch.from_numpy(resample_poly(y, 1, 3).astype(np.float32)), vad, sampling_rate=16000)
        r["vad_speech_s"] = round(sum(t["end"] - t["start"] for t in ts) / 16000, 2)
        r["start_ms"], r["end_ms"], r["active"] = active_span(y, SR)
        r["dur_ms"] = int(len(y) / SR * 1000)
        if r["vad_speech_s"] > a.max_speech_s and r["legacy"] not in MOUTH: stats[r["legacy"]][f"{r['src']}_vad_speech"] += 1; continue
        keep.append(r)
        if i % 500 == 0: log(f"vad {i}/{len(cands)}")
    log(f"{len(keep)} pass the voice check")

    # 3. leaf from the v9s leaf head, restricted to the legacy label's leaves
    onto = json.loads(a.ontology.read_text()); leaves = [n for n in onto["nodes"] if not n.get("group")]
    LEAVES = [n["id"] for n in leaves]; leg = {n["id"]: n["legacy_label"] for n in leaves}
    if not a.no_gpu and keep:
        import torch
        from transformers import ClapFeatureExtractor, ClapModel
        from train_clap_v8 import N_FFT, HOP, FRAMES
        dev = "cuda"
        model = ClapModel.from_pretrained(str(a.leaf_model)).to(dev).eval()
        lh = torch.nn.Linear(model.config.projection_dim, len(LEAVES)).to(dev)
        lh.load_state_dict(torch.load(a.leaf_model / "leaf_head.pt", map_location=dev))
        fe = ClapFeatureExtractor.from_pretrained("laion/clap-htsat-unfused")
        fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T).to(dev); win = torch.hann_window(N_FFT, periodic=True, device=dev)
        with torch.no_grad():
            for i in range(0, len(keep), 32):
                x = torch.from_numpy(np.stack([load_clip(r["path"]) for r in keep[i:i + 32]])).to(dev)
                s = torch.stft(x, N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
                m = (10.0 * torch.log10(torch.clamp(torch.einsum("mf,bft->btm", fb, s.real ** 2 + s.imag ** 2), min=1e-10)))[:, :FRAMES, :]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = model.get_audio_features(input_features=m.unsqueeze(1), is_longer=torch.zeros(len(x), 1, dtype=torch.bool, device=dev))
                P = torch.sigmoid(lh(torch.nn.functional.normalize(e.float(), dim=-1) * 10.0)).cpu().numpy()
                for r, p in zip(keep[i:i + 32], P):
                    js = [j for j, l in enumerate(LEAVES) if leg[l] == r["legacy"]]
                    j = max(js, key=lambda j: p[j]); r["leaf"], r["leaf_p"] = LEAVES[j], round(float(p[j]), 3)
                    r["leaf_top3"] = [(LEAVES[k], round(float(p[k]), 3)) for k in np.argsort(-p)[:3]]
    for r in keep:
        r.setdefault("leaf", None)
        stats[r["legacy"]][f"{r['src']}_stem_{'train' if r['split'] == 'train' else 'heldout'}"] += 1
        if r["split"] == "train":
            stats[f"leaf:{r['leaf']}"]["stems"] += 1; stats[f"leaf:{r['leaf']}"][f"lic:{r['licence']}"] += 1
            stats[f"leaf:{r['leaf']}"]["seconds"] += round((r["end_ms"] - r["start_ms"]) / 1000)
    with open(a.out / "stems_pool.jsonl", "w", encoding="utf-8") as fh:
        for r in keep: fh.write(json.dumps(r) + "\n")
    with open(a.out / "voices_pool.jsonl", "w", encoding="utf-8") as fh:
        for r in voices: fh.write(json.dumps(r) + "\n")
    json.dump({k: dict(v) for k, v in stats.items()}, open(a.out / "inventory_pool.json", "w"), indent=1)
    log("STEM_INVENTORY_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
