#!/usr/bin/env python3
"""CLAP-ASMR v9: a leaf head over ontology v2 (53 leaves) next to v8's 20-label legacy head.

Two stages, one script:
  --stage base      from a general CLAP checkpoint (laion/clap-htsat-unfused), on aoxo/t2a-base-ds: events/ (AudioSet +
                    FSD50K) and, when present, speech/ manifests. Each row has leaf targets; a leaf is supervised only
                    for sources that can label it (the leaves that source ever marks positive), the rest are masked.
                    The legacy head learns the roll-up (legacy = any of its leaves) on the legacy labels those leaves
                    cover. Val = 10% of train by source id; test = the sources' own eval splits.
  --stage finetune  from a v9-base dir: v8's soundgasm rows (people, tier-3 trigger windows, decided replay clips;
                    train_clap_v8.build_rows, same split by recording) on the legacy head, plus a share of event rows
                    so the leaves are not forgotten. On soundgasm rows the leaves also get a roll-up loss: the noisy-OR
                    of a legacy label's leaves must match the legacy target. Checkpoint picked by held-out people's
                    val macro AP, as for v8.
Both stages add CLAP's contrastive loss on one positive label's prompt per row (leaf names for event rows).

The saved dir is a CLAP model plus head.pt (legacy, 20 x 512: the same file v8 tools read, so train_clap_v8.py
--eval-only, pool_clap8_labels.py and score_queue_v8.py score it unchanged), leaf_head.pt and v9_meta.json.

  python train_clap_v9.py --stage base --init laion/clap-htsat-unfused --ontology ontology/ontology_v2.json \\
      --events /workspace/base_ds/events/manifest.jsonl --out /workspace/clap_v9_base
  python train_clap_v9.py --stage finetune --init D:/t2a/clap_v9/base/best --ontology ... --events ... \\
      <train_clap_v8.py's --fused/--humans/--clips/--trigger-manifest/--exclude/--external> --out D:/t2a/clap_v9/ft
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, sys, threading, time
from collections import Counter, defaultdict
from pathlib import Path
from queue import Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from train_clap_v8 import FRAMES, MELS, N_FFT, HOP, EXT_MAP, TRIGGERS, build_rows, load_clip, prompts


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_ontology(p: Path):
    d = json.loads(p.read_text())
    leaves = [n for n in d["nodes"] if not n.get("group")]
    return [n["id"] for n in leaves], {n["id"]: n["legacy_label"] for n in leaves}, {n["id"]: n["name"] for n in leaves}


def event_rows(manifests: list[Path], LEAVES: list[str], legacy: dict, seed_split: int = 10) -> dict[str, list[dict]]:
    """events/ and speech/ manifest rows -> train / val / test rows with leaf and legacy targets and masks."""
    raw = []
    for m in manifests:
        root = m.parent.parent                      # manifests live at <repo>/<part>/manifest.jsonl; paths are repo-relative
        for l in open(m, encoding="utf-8"):
            r = json.loads(l); r["abs"] = str(root / r["path"]); raw.append(r)
    covered = defaultdict(set)                      # a source labels a leaf only if it ever marks it positive
    for r in raw: covered[r["source"]].update(r["ontology_ids"])
    li = {l: j for j, l in enumerate(LEAVES)}
    rows = defaultdict(list)
    for r in raw:
        y = np.zeros(len(LEAVES), np.float32); m = np.zeros(len(LEAVES), np.float32)
        for l in covered[r["source"]]: m[li[l]] = 1.0
        for l in r["ontology_ids"]: y[li[l]] = 1.0
        yl = np.zeros(len(LABELS), np.float32); ml = np.zeros(len(LABELS), np.float32)
        for l in covered[r["source"]]: ml[LABELS.index(legacy[l])] = 1.0
        for l in r["ontology_ids"]: yl[LABELS.index(legacy[l])] = 1.0
        sp = r.get("split", "train")
        if sp == "train" and int(hashlib.sha1(f"{r['source']}:{r['source_id']}".encode()).hexdigest(), 16) % seed_split == 0: sp = "val"
        rows[sp].append({"uid": f"{r['source']}:{r['source_id']}", "path": r["abs"], "source": r["source"], "yleaf": y, "mleaf": m,
                         "y": yl, "m": ml, "w": 1.0, "kind": "event"})
    for k, v in rows.items(): log(f"event rows {k}: {len(v)} ({dict(Counter(r['source'] for r in v))})")
    log("coverage " + "; ".join(f"{s}: {len(c)} leaves" for s, c in covered.items()))
    return rows


def ap_table(Y: np.ndarray, M: np.ndarray, P: np.ndarray, names: list[str], min_pos: int = 3) -> dict:
    from sklearn.metrics import average_precision_score
    Y = Y >= 0.5; M = M > 0; aps, pos = {}, {}
    for j, c in enumerate(names):
        k = M[:, j]
        if Y[k, j].sum() >= min_pos and (~Y[k, j]).sum() >= min_pos:
            aps[c] = float(average_precision_score(Y[k, j], P[k, j])); pos[c] = int(Y[k, j].sum())
    return {"mAP": float(np.mean(list(aps.values()))) if aps else 0.0, "ap": {c: round(v, 4) for c, v in aps.items()}, "pos": pos}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["base", "finetune"], required=True)
    ap.add_argument("--init", required=True, help="base: a general CLAP (hub id or dir); finetune: a v9-base dir")
    ap.add_argument("--base", default="laion/clap-htsat-unfused", help="processor / feature extractor")
    ap.add_argument("--ontology", type=Path, required=True)
    ap.add_argument("--events", type=Path, nargs="+", required=True, help="events/ (and speech/) manifest.jsonl files")
    ap.add_argument("--out", type=Path, required=True)
    # finetune: train_clap_v8.py's inputs
    ap.add_argument("--fused", type=Path); ap.add_argument("--humans", type=Path, nargs="*", default=[])
    ap.add_argument("--clips", type=Path, nargs="*", default=[]); ap.add_argument("--trigger-manifest", type=Path, nargs="*", default=[])
    ap.add_argument("--exclude", type=Path, nargs="*", default=[]); ap.add_argument("--external", type=Path, default=None)
    ap.add_argument("--human-weight", type=float, default=3.0)
    ap.add_argument("--pos", type=float, default=0.9); ap.add_argument("--neg", type=float, default=0.1)
    ap.add_argument("--mix", default="0.17,0.34,0.34,0.15", help="finetune batch shares: human, trigger, replay, event")
    ap.add_argument("--rollup-weight", type=float, default=0.5, help="finetune: leaves' noisy-OR vs legacy targets on soundgasm rows")
    ap.add_argument("--legacy-weight", type=float, default=0.5, help="base: legacy head loss next to the leaf loss")
    ap.add_argument("--max-events-eval", type=int, default=4000, help="cap on event rows scored per eval")
    ap.add_argument("--batch", type=int, default=48); ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--accum", type=int, default=1); ap.add_argument("--max-vram-gb", type=float, default=0)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--text-lr", type=float, default=5e-6); ap.add_argument("--clip-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=300); ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="score --init (a v9 dir) on event test rows (and people, finetune inputs)")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import ClapFeatureExtractor, ClapModel, ClapProcessor
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = "cuda"
    if a.max_vram_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    LEAVES, legacy, leaf_name = load_ontology(a.ontology)
    groups_of = [[j for j, l in enumerate(LEAVES) if legacy[l] == c] for c in LABELS]      # legacy label -> its leaves
    ev = event_rows(a.events, LEAVES, legacy)
    if a.stage == "finetune":
        a.clips = [Path(c) for c in a.clips]
        sg = build_rows(a)
        for k in ("human_train", "human_val", "human_test", "trigger", "replay"):
            for r in sg.get(k, []): r["kind"] = "sg"
        train_sets = [sg["human_train"], sg["trigger"], sg["replay"], ev["train"]]
        mix = np.array([float(x) for x in a.mix.split(",")])
    else:
        sg = {}
        train_sets = [ev["train"]]; mix = np.array([1.0])
    for i, s in enumerate(train_sets):
        if not s: mix[i] = 0
    mix = mix / mix.sum()

    proc = ClapProcessor.from_pretrained(a.base)
    model = ClapModel.from_pretrained(str(a.init)).to(dev)
    for mod in model.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)): mod.eval(); [p.requires_grad_(False) for p in mod.parameters()]
    D = model.config.projection_dim
    head = torch.nn.Linear(D, len(LABELS)).to(dev); leaf_head = torch.nn.Linear(D, len(LEAVES)).to(dev)
    init = Path(str(a.init)); has_leaf = True
    if (init / "leaf_head.pt").exists():
        head.load_state_dict(torch.load(init / "head.pt", map_location=dev)); leaf_head.load_state_dict(torch.load(init / "leaf_head.pt", map_location=dev))
        log(f"heads warm-started from {init}")
    elif a.eval_only and (init / "head.pt").exists():        # a v8 checkpoint: legacy head only, leaf scores are meaningless
        head.load_state_dict(torch.load(init / "head.pt", map_location=dev)); has_leaf = False
        log(f"{init} is a v8 checkpoint: legacy head only")
    elif a.stage == "finetune" or a.eval_only: raise SystemExit(f"{init} has no leaf_head.pt")
    fe = ClapFeatureExtractor.from_pretrained(a.base)
    fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T).to(dev)
    win = torch.hann_window(N_FFT, periodic=True, device=dev)
    G = torch.zeros(len(LABELS), len(LEAVES), device=dev)                   # legacy x leaf membership
    for i, js in enumerate(groups_of): G[i, js] = 1.0

    def mels(x):
        spec = torch.stft(x, N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
        mel = torch.einsum("mf,bft->btm", fb, spec.real ** 2 + spec.imag ** 2)
        return (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, :FRAMES, :]

    def augment(m, rng):
        m = m + torch.empty(m.shape[0], 1, 1, device=dev).uniform_(-6, 6)
        for i in range(m.shape[0]):
            f0 = rng.randrange(0, MELS - 6); m[i, :, f0:f0 + rng.randrange(1, 6)] = -100.0
            t0 = rng.randrange(0, FRAMES - 80); m[i, t0:t0 + rng.randrange(1, 80), :] = -100.0
        return m

    def audio_emb(x, train, rng=None):
        m = mels(x)
        if train and rng is not None: m = augment(m, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.get_audio_features(input_features=m.unsqueeze(1), is_longer=torch.zeros(len(x), 1, dtype=torch.bool, device=dev))
        return torch.nn.functional.normalize(e.float(), dim=-1)

    def rollup(leaf_logits):
        """noisy-OR over each legacy label's leaves: P(legacy) = 1 - prod(1 - P(leaf)), in log space."""
        log_not = torch.nn.functional.logsigmoid(-leaf_logits)                # log(1 - p)
        return 1.0 - torch.exp(log_not @ G.T)

    tower = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": list(head.parameters()) + list(leaf_head.parameters()), "lr": a.head_lr, "weight_decay": 0.0},
              {"params": [p for n, p in tower if not n.startswith("text_")], "lr": a.lr, "weight_decay": 0.01},
              {"params": [p for n, p in tower if n.startswith("text_")], "lr": a.text_lr, "weight_decay": 0.01}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98)); base_lr = [g["lr"] for g in groups]
    lr_mult = lambda s: s / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, a.max_steps - a.warmup))))

    q: Queue = Queue(maxsize=8); stop = threading.Event()

    def feeder(seed):
        rng = random.Random(seed)
        while not stop.is_set():
            picks = [train_sets[i][rng.randrange(len(train_sets[i]))]
                     for i in np.random.default_rng(rng.randrange(1 << 30)).choice(len(train_sets), a.batch, p=mix)]
            xs, keep = [], []
            for r in picks:
                try: xs.append(load_clip(r["path"])); keep.append(r)
                except Exception: continue
            if keep: q.put((torch.from_numpy(np.stack(xs)).pin_memory(), keep))
    if not a.eval_only:
        for i in range(a.workers): threading.Thread(target=feeder, args=(a.seed * 100 + i,), daemon=True).start()

    @torch.no_grad()
    def predict(rs):
        model.eval(); pl, pf = [], []
        for i in range(0, len(rs), 32):
            xs = []
            for r in rs[i:i + 32]:
                try: xs.append(load_clip(r["path"]))
                except Exception: xs.append(np.zeros(480000, np.float32))
            e = audio_emb(torch.from_numpy(np.stack(xs)).to(dev), False) * 10.0
            pl.append(torch.sigmoid(head(e)).cpu().numpy()); pf.append(torch.sigmoid(leaf_head(e)).cpu().numpy())
        model.train()
        z = lambda n: np.zeros((0, n), np.float32)
        return (np.concatenate(pl) if pl else z(len(LABELS))), (np.concatenate(pf) if pf else z(len(LEAVES)))

    def eval_events(step, split):
        rs = ev.get(split, [])
        if len(rs) > a.max_events_eval: rs = random.Random(1).sample(rs, a.max_events_eval)
        if not rs: return 0.0
        PL, PF = predict(rs)
        lf = ap_table(np.stack([r["yleaf"] for r in rs]), np.stack([r["mleaf"] for r in rs]), PF, LEAVES)
        lg = ap_table(np.stack([r["y"] for r in rs]), np.stack([r["m"] for r in rs]), PL, LABELS)
        np.savez(a.out / f"preds_events_{split}.npz", uids=np.array([r["uid"] for r in rs]), PF=PF, PL=PL,
                 YF=np.stack([r["yleaf"] for r in rs]), MF=np.stack([r["mleaf"] for r in rs]),
                 Y=np.stack([r["y"] for r in rs]), M=np.stack([r["m"] for r in rs]), leaves=np.array(LEAVES), labels=np.array(LABELS), has_leaf=np.array(has_leaf))
        log(f"EVAL events {split} step={step} leaf mAP={lf['mAP']:.3f} ({len(lf['ap'])} leaves) legacy mAP={lg['mAP']:.3f} | "
            + " ".join(f"{c}={v:.2f}" for c, v in sorted(lf["ap"].items())))
        with open(a.out / "eval.jsonl", "a") as fh: fh.write(json.dumps({"step": step, "set": f"events_{split}", "leaf": lf, "legacy": lg}) + "\n")
        return lf["mAP"]

    def eval_people(step, split):
        rs = sg.get(f"human_{split}", [])
        if not rs: return 0.0
        PL, PF = predict(rs)
        Y, M = np.stack([r["y"] for r in rs]), np.stack([r["m"] for r in rs])
        s = ap_table(Y, M, PL, LABELS)
        PR = rollup(torch.logit(torch.from_numpy(PF).to(dev).clamp(1e-6, 1 - 1e-6))).cpu().numpy()
        sr = ap_table(Y, M, PR, LABELS)
        np.savez(a.out / f"preds_{split}.npz", uids=np.array([r["uid"] for r in rs]), P=PL, P_rollup=PR, PF=PF, Y=Y, M=M,
                 labels=np.array(LABELS), leaves=np.array(LEAVES))
        log(f"EVAL people {split} step={step} mAP={s['mAP']:.3f} (leaf roll-up {sr['mAP']:.3f}) | "
            + " ".join(f"{c}={v:.2f}" for c, v in sorted(s["ap"].items())))
        with open(a.out / "eval.jsonl", "a") as fh: fh.write(json.dumps({"step": step, "set": f"people_{split}", **s, "rollup": sr}) + "\n")
        return s["mAP"]

    def save():
        d = a.out / "best"; d.mkdir(exist_ok=True)
        model.save_pretrained(d); proc.save_pretrained(d)
        torch.save(head.state_dict(), d / "head.pt"); torch.save(leaf_head.state_dict(), d / "leaf_head.pt")
        json.dump({"labels": LABELS, "leaves": LEAVES, "leaf_legacy": legacy, "leaf_names": leaf_name, "init": str(a.init),
                   "stage": a.stage, "ontology": json.loads(a.ontology.read_text()).get("version")}, open(d / "v9_meta.json", "w"), indent=1)
        json.dump({"labels": LABELS, "init": str(a.init), "frozen_tower": False}, open(d / "v8_meta.json", "w"))

    def external():
        if not (a.external and a.external.exists()): return
        ext = [c for c in json.loads(a.external.read_text()) if EXT_MAP.get(c["label"], c["label"]) in LABELS]
        P, _ = predict([{"path": c["wav"]} for c in ext]); tix = [LABELS.index(t) for t in TRIGGERS]
        top, cnt = Counter(), Counter()
        for c, p in zip(ext, P):
            t = EXT_MAP.get(c["label"], c["label"]); cnt[t] += 1; top[t] += TRIGGERS[int(np.argmax(p[tix]))] == t
        log("EXTERNAL " + " ".join(f"{t}: top {100 * top[t] / cnt[t]:.0f}%" for t in cnt)
            + f" | overall top-trigger {100 * sum(top.values()) / max(1, sum(cnt.values())):.0f}%")

    select_metric = (lambda s: eval_people(s, "val")) if a.stage == "finetune" else (lambda s: eval_events(s, "val"))
    if a.eval_only:
        eval_events(0, "test")
        if a.stage == "finetune": eval_people(0, "val"); eval_people(0, "test"); external()
        log("EVAL_ONLY_DONE"); return 0

    def leaf_prompt(l):
        n = leaf_name[l].split("(")[0].strip().lower()
        return random.choice([f"ASMR {n}, close-mic binaural recording", f"the sound of {n}", f"{n} sounds close to a microphone"])

    def micro_step(x, rs):
        x = x.to(dev, non_blocking=True)
        ae = audio_emb(x, True, rng); e = ae * 10.0
        lg, lf = head(e), leaf_head(e)
        T = lambda k: torch.from_numpy(np.stack([r[k] for r in rs])).to(dev)
        W = torch.tensor([r["w"] for r in rs], device=dev)[:, None]
        Y, M = T("y"), T("m")
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        loss_legacy = (bce(lg, Y, reduction="none") * M * W).sum() / (M * W).sum().clamp(min=1)
        ev_ix = [i for i, r in enumerate(rs) if r["kind"] == "event"]; sg_ix = [i for i, r in enumerate(rs) if r["kind"] == "sg"]
        loss = (a.legacy_weight if a.stage == "base" else 1.0) * loss_legacy
        if ev_ix:
            i = torch.tensor(ev_ix, device=dev)
            YF = torch.from_numpy(np.stack([rs[k]["yleaf"] for k in ev_ix])).to(dev); MF = torch.from_numpy(np.stack([rs[k]["mleaf"] for k in ev_ix])).to(dev)
            loss = loss + (bce(lf[i], YF, reduction="none") * MF).sum() / MF.sum().clamp(min=1)
        if sg_ix and a.rollup_weight > 0:
            i = torch.tensor(sg_ix, device=dev)
            PR = rollup(lf[i]).clamp(1e-6, 1 - 1e-6)
            r_loss = torch.nn.functional.binary_cross_entropy(PR, Y[i], reduction="none")
            loss = loss + a.rollup_weight * (r_loss * M[i] * W[i]).sum() / (M[i] * W[i]).sum().clamp(min=1)
        if a.clip_weight > 0:
            pos = []
            for k, r in enumerate(rs):
                if r["kind"] == "event":
                    c = [LEAVES[j] for j in np.flatnonzero(r["yleaf"] >= 0.5)]
                    if c: pos.append((k, "leaf:" + rng.choice(c)))
                else:
                    c = [LABELS[j] for j in range(len(LABELS)) if r["y"][j] >= 0.5 and r["m"][j] > 0]
                    if c: pos.append((k, "legacy:" + rng.choice(c)))
            if len(pos) >= 2:
                idx = torch.tensor([k for k, _ in pos], device=dev); lab = [c for _, c in pos]
                texts = [leaf_prompt(c[5:]) if c.startswith("leaf:") else rng.choice(prompts(c[7:])) for c in lab]
                t = proc(text=texts, return_tensors="pt", padding=True).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16): te = model.get_text_features(**t)
                te = torch.nn.functional.normalize(te.float(), dim=-1); scale = model.logit_scale_a.exp().clamp(max=100)
                same = torch.tensor([[x == y for y in lab] for x in lab], dtype=torch.float32, device=dev)
                la = (scale * ae[idx] @ te.T).log_softmax(-1); lt = (scale * te @ ae[idx].T).log_softmax(-1)
                loss = loss + a.clip_weight * (-(la * same).sum(-1) / same.sum(-1) - (lt * same).sum(-1) / same.sum(-1)).mean() / 2
        (loss / a.accum).backward()
        return loss.item()

    best, step, t0, run, n = -1.0, 0, time.time(), 0.0, 0
    rng = random.Random(a.seed)
    model.train()
    while step < a.max_steps:
        for g, b in zip(opt.param_groups, base_lr): g["lr"] = b * lr_mult(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum): run += micro_step(*q.get()) / a.accum
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step()
        step += 1; n += 1
        if step % 50 == 0:
            log(f"step {step}/{a.max_steps} loss={run / n:.4f} {step / (time.time() - t0):.2f} it/s "
                f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"); run = n = 0
        if step % a.eval_every == 0 or step == a.max_steps:
            m = select_metric(step)
            if m > best: best = m; save(); log(f"saved best (val {m:.3f}) step={step}")
    stop.set()
    d = a.out / "best"
    model = ClapModel.from_pretrained(str(d)).to(dev)
    head.load_state_dict(torch.load(d / "head.pt", map_location=dev)); leaf_head.load_state_dict(torch.load(d / "leaf_head.pt", map_location=dev))
    eval_events(step, "test")
    if a.stage == "finetune": eval_people(step, "test"); external()
    log("TRAIN_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
