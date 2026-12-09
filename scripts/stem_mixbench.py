#!/usr/bin/env python3
"""MixBench: a test set whose answers are certain, because we put the sounds in ourselves (research server, fixed paths).

Test sounds are stems no run has trained on: (a) batch-3 YouTube clips and the pool's val/test stems whose recording is in
no training source, and (b) a carve-out of whole recordings (about 20% per label) from the phase-3 and open stems, which
are then removed from the training lists (stems_*_train.jsonl). Voices are held-out voice-only rows (human val/test), so no
model has heard them either. Mixes come from StemMixer with a fixed seed, so every model is scored on the same audio.

  multi/   default mixer (1-4 sounds, voice half the time, noise)         -> ~2,000 clips
  single/  one sound, always under a voice, sound-vs-voice -12..+6 dB    -> ~2,000 clips, the cleanest "find the sound under a voice" test

  python stem_mixbench.py   (writes D:/t2a/mixbench/{stems_bench.jsonl, exclude_recs.txt, stems_p3_train.jsonl, stems_open_vad_train.jsonl, multi/, single/})
"""
import json, random, sys, collections
from pathlib import Path
import numpy as np, soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_clap_v8 import rec_of, LABELS
from stem_mixer import StemMixer, MixConfig

X = Path("D:/t2a/exp_fp"); B = Path("D:/t2a/mixbench"); ST = Path("D:/t2a/stems")
PHY = LABELS[6:17]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
recof = lambda r: r.get("rec") or r.get("group") or rec_of(str(r["uid"]))


def main(n_multi=2000, n_single=2000, carve=0.2, seed=7):
    rows = rd(X / "rows_v86_gap.jsonl")
    held = [r for r in rows if r["kind"] in ("human_val", "human_test")]
    p3, op, pool, b3 = rd(ST / "p3/stems_p3.jsonl"), rd(ST / "stems_open_vad.jsonl"), rd(ST / "stems_pool.jsonl"), rd(ST / "b3/stems_b3.jsonl")
    trained = {rec_of(r["uid"]) for r in rows} | {recof(r) for r in p3} | {recof(r) for r in op} | {recof(r) for r in pool if r["split"] == "train"}
    unseen = [r for r in b3 + [r for r in pool if r["split"] != "train"] if recof(r) not in trained and r.get("leaf")]
    for r in unseen: r["bench_src"] = "unseen"
    rng = random.Random(seed); car, keep = [], {"p3": [], "op": []}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for tag, rs in (("p3", p3), ("op", op)):
        for r in rs: by[r["legacy"]][recof(r)].append((tag, r))
    carved = set()
    for lg, recs in by.items():
        ks = sorted(recs)
        if lg in PHY + ["something else"] and len(ks) >= 5:
            carved |= {k for k in rng.sample(ks, max(1, round(carve * len(ks))))}
    for tag, rs in (("p3", p3), ("op", op)):
        for r in rs:
            if recof(r) in carved and r["legacy"] in PHY + ["something else"]: r["bench_src"] = "carved"; car.append(r)
            else: keep[tag].append(r)
    B.mkdir(exist_ok=True)
    (B / "exclude_recs.txt").write_text("\n".join(sorted({recof(r) for r in car})) + "\n")
    for tag, f in (("p3", "stems_p3_train.jsonl"), ("op", "stems_open_vad_train.jsonl")):
        (B / f).write_text("".join(json.dumps(r) + "\n" for r in keep[tag]), encoding="utf-8")
    bench = unseen + car
    (B / "stems_bench.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bench), encoding="utf-8")
    print("bench stems", len(bench), "unseen", len(unseen), "carved", len(car), "from", len(carved), "recordings; kept for training: p3", len(keep["p3"]), "open", len(keep["op"]), flush=True)
    print("bench stems per legacy label", dict(collections.Counter(r["legacy"] for r in bench)), flush=True)
    voices = [r for r in held if any(LABELS[j] in ("whispering", "normal speech") and r["y"][j] >= .5 for j in range(20))
              and not any(LABELS[j] in PHY and r["y"][j] >= .5 and r["m"][j] > 0 for j in range(20))]
    print("voices", len(voices), flush=True)
    for name, n, cfg in (("multi", n_multi, MixConfig(balance=0.0)), ("single", n_single, MixConfig(balance=0.0, n_sounds=(1, 0, 0, 0), p_voice=1.0))):
        mx = StemMixer(bench, voices, cfg); (B / name).mkdir(exist_ok=True); man = []; i = 0; tries = 0
        while len(man) < n and tries < 3 * n:
            r = random.Random(seed * 100003 + tries); tries += 1
            try: out, info = mx.mix(r)
            except Exception: continue
            if cfg.p_voice == 1.0 and not any(t.get("voice") for t in info.get("meta", [{"voice": True}])): pass
            p = B / name / f"{len(man):05d}.flac"; sf.write(str(p), out, 48000, format="FLAC")
            man.append({"id": f"{name}:{len(man)}", "path": p.as_posix(), "y": info["y"].tolist(), "m": info["m"].tolist(), "leaves": info["leaves"],
                        "stems": [s["source"] for s in info["spans"] if not s.get("approx")][:4], "n_labels": len(info["labels"])})
        (B / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in man), encoding="utf-8")
        pos = {LABELS[j]: int(sum(r["y"][j] >= .5 and r["m"][j] > 0 for r in man)) for j in range(20)}
        print(name, len(man), "clips; positives", pos, flush=True)


if __name__ == "__main__": main()
