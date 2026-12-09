#!/usr/bin/env python3
"""CLAP-ASMR v8: fine-tune CLAP v7 (stage 2) on what people heard, plus the trigger windows two signals agree on.

People are the ground truth. Three kinds of training rows, each a 6 s clip on disk, decoded on the fly (mel shards
would be 128 KB a row; the clips are ~36 KB mp3s already on this disk), each with a soft target per label and a mask
of the labels that target speaks for:
  human    every clip a person labelled (Ear Check kits + ASMR Board): target = share of its people who ticked the
           label, over the labels their menu offered. Recordings split 60/20/20 train / val / test: val picks the
           checkpoint, test is read once at the end.
  trigger  YouTube trigger windows where Gemini hears the sound the video's title names (rank_for_people.py tier 3):
           target = fused P (fuse_labels.py) for every label.
  replay   in-domain clips whose fused P is decided for every label (each <= --neg or >= --pos): keeps v7's vocal
           knowledge while the triggers move in.
No trigger or replay row comes from a recording in val or test.

Loss: masked BCE on a 20-label head (human rows weighted --human-weight) + CLAP's contrastive loss on one positive
label's prompt per row, so the text tower stays aligned for zero-shot use. --freeze-tower trains the head alone on
frozen v7 embeddings: the baseline v8 has to beat on the same rows.

  python train_clap_v8.py --init D:/t2a/emb/ckpt/v7_ckpt/stage2_best --fused D:/t2a/fused/fused.jsonl \\
      --humans D:/t2a/fused/humans/*.jsonl D:/t2a/fused/crowd_all.jsonl --clips D:/t2a/pool D:/t2a/pool_yt ... \\
      --trigger-manifest D:/t2a/pool_ytdense_all/site_manifest.jsonl --external D:/t2a/gate_ext48/clips.json --out D:/t2a/clap_v8
"""
from __future__ import annotations
import argparse, glob, hashlib, json, math, random, re, sys, threading, time
from collections import defaultdict
from pathlib import Path
from queue import Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS

SR, MAX_S, FRAMES, MELS, N_FFT, HOP = 48000, 480000, 1001, 64, 1024, 480
OLD_MENU = [l for l in LABELS if l != "spraying"]        # Ear Check kits before spraying was on the menu
EXT_MAP = {"page turning": "paper rustling", "typing": "tapping"}
TRIGGERS = ["tapping", "scratching", "crinkling", "brushing", "liquid", "spraying", "microphone touching", "sticky",
            "fabric rustling", "paper rustling", "cutting"]
PROBES = {"brushing": ["a soft brush moving across a microphone", "bristles sweeping"],
          "liquid": ["pouring liquid", "water sloshing in a bottle"], "spraying": ["a spray bottle spraying mist"],
          "silence / room tone": ["quiet room tone, silence"], "background music": ["soft music playing in the background"],
          "normal speech": ["a person talking in a normal voice"], "something else": ["an unusual ASMR sound"]}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def prompts(c: str) -> list[str]:
    return [f"ASMR {c}, close-mic binaural recording", f"the sound of {c}", f"{c} sounds close to a microphone"] + PROBES.get(c, [])


def rec_of(uid: str) -> str:
    return uid.rsplit(":", 1)[0] if uid.startswith("yt:") else re.sub(r"_\d+$", "", uid)


def safe(uid: str) -> str: return re.sub(r"[^A-Za-z0-9_.-]", "_", uid)


def split_of(rec: str) -> str:
    h = int(hashlib.sha1(rec.encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else "val" if h < 8 else "test"


def load_clip(path: str) -> np.ndarray:
    """mp3 / wav -> 10 s at 48 kHz mono float32, repeated to fill (v7's training input)."""
    import io, os
    import soundfile as sf
    from scipy.signal import resample_poly
    p = os.path.abspath(path)                  # clip names are full source paths: past Windows' 260-char limit
    if os.name == "nt" and not p.startswith("\\\\?\\"): p = "\\\\?\\" + p
    with open(p, "rb") as fh: y, s = sf.read(io.BytesIO(fh.read()), dtype="float32", always_2d=True)
    y = y.mean(1)
    if s != SR:
        g = math.gcd(SR, s); y = resample_poly(y, SR // g, s // g).astype(np.float32)
    y = y[:MAX_S]
    if y.size == 0: raise ValueError("empty")
    if y.size < MAX_S: y = np.pad(np.tile(y, MAX_S // y.size), (0, MAX_S % y.size))
    return y


def build_rows(a) -> dict[str, list[dict]]:
    files = {}
    for d in a.clips:
        for f in glob.glob(str(d / "pool_*" / "clips" / "*.mp3")): files.setdefault(Path(f).stem, f)
    drop = {u.strip() for f in a.exclude for u in open(f, encoding="utf-8") if u.strip()}
    dropped = lambda u: u in drop or rec_of(u) in drop      # a list may name uids or whole recordings
    fused = {u: p for u, p in ((json.loads(l)["uid"], json.loads(l)["probs"]) for l in open(a.fused, encoding="utf-8")) if not dropped(u)}
    # people: one vote per person per clip, over that person's menu
    votes: dict[str, dict[str, tuple[set, set]]] = defaultdict(dict)
    for f in a.humans:
        crowd_file = "crowd" in f.name
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if not r.get("uid") or r.get("skipped") or dropped(r["uid"]): continue
            who = r.get("who") or f.stem
            menu = set(r.get("menu") or (LABELS if crowd_file or who.startswith("crowd:") else OLD_MENU))
            votes[r["uid"]][who] = (set(r["labels"]) & set(LABELS), menu)
    rows = defaultdict(list)
    held = set()
    for uid, people in votes.items():
        f = files.get(safe(uid))
        if not f: continue
        y = np.zeros(len(LABELS), np.float32); m = np.zeros(len(LABELS), np.float32)
        for j, c in enumerate(LABELS):
            judges = [labs for labs, menu in people.values() if c in menu]
            if judges: y[j] = sum(c in labs for labs in judges) / len(judges); m[j] = 1.0
        try: load_clip(f)                      # people's clips are few and all evaluated: drop any unreadable one now
        except Exception: continue
        sp = split_of(rec_of(uid))
        if sp != "train": held.add(rec_of(uid))
        rows[f"human_{sp}"].append({"uid": uid, "path": f, "y": y, "m": m, "w": a.human_weight, "n_people": len(people)})
    full = np.ones(len(LABELS), np.float32)
    for l in (l for f in a.trigger_manifest for l in open(f, encoding="utf-8")):
        r = json.loads(l)
        if (r.get("info") or {}).get("tier") != 3 or r["uid"] not in fused or rec_of(r["uid"]) in held or dropped(r["uid"]): continue
        rows["trigger"].append({"uid": r["uid"], "path": r["path"], "y": np.array([fused[r["uid"]][c] for c in LABELS], np.float32),
                                "m": full, "w": 1.0})
    trig = {x["uid"] for x in rows["trigger"]}
    for uid, p in fused.items():
        if uid in votes or uid in trig: continue
        f = files.get(safe(uid))
        if not f or rec_of(uid) in held: continue
        v = np.array([p[c] for c in LABELS], np.float32)
        if np.all((v <= a.neg) | (v >= a.pos)): rows["replay"].append({"uid": uid, "path": f, "y": v, "m": full, "w": 1.0})
    for k, v in rows.items(): log(f"rows {k}: {len(v)}")
    return rows


def load_rows_file(path: Path, human_weight: float) -> dict[str, list[dict]]:
    """A dump of build_rows() output, one {kind, uid, path, y[20], m[20]} per line in LABELS order; file order is kept.
    People's rows get --human-weight like build_rows() gives them."""
    rows = defaultdict(list)
    for l in open(path, encoding="utf-8"):
        r = json.loads(l); k = r["kind"]
        rows[k].append({"uid": r["uid"], "path": r["path"], "y": np.asarray(r["y"], np.float32), "m": np.asarray(r["m"], np.float32),
                        "w": human_weight if k.startswith("human_") else 1.0})
    for k, v in rows.items(): log(f"rows {k}: {len(v)} (from {path.name})")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True, help="CLAP v7 checkpoint dir (warm start)")
    ap.add_argument("--base", default="laion/clap-htsat-unfused")
    ap.add_argument("--rows-file", type=Path, default=None,
                    help="load the rows from this build_rows() dump instead of building them (then --fused/--humans/--clips/--trigger-manifest are not needed)")
    ap.add_argument("--fused", type=Path, default=None)
    ap.add_argument("--humans", type=Path, nargs="+", default=[])
    ap.add_argument("--clips", type=Path, nargs="+", default=[], help="pool dirs: clips under pool_*/clips")
    ap.add_argument("--trigger-manifest", type=Path, nargs="+", default=[],
                    help="manifests whose tier-3 rows (two signals agree on the sound) become trigger rows")
    ap.add_argument("--eval-only", action="store_true",
                    help="score --init (a v8 dir with head.pt) on today's val/test people and the external clips; no training")
    ap.add_argument("--external", type=Path, default=None, help="human-labelled trigger clips (clips.json) for the final check")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="uid or recording lists never to train or evaluate on (content_filter.py's blocked_uids / blocked_recordings)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-head", action="store_true", help="warm-start the head too (--init is a v8 dir with head.pt)")
    ap.add_argument("--save-preds", action="store_true", help="--eval-only: also write preds_<split>.npz (uids, P, Y, M) for paired comparisons")
    ap.add_argument("--voice-mix", type=float, default=0.5,
                    help="share of no-voice training rows laid under a training voice (sound -12..+6 dB vs voice, labels unioned); "
                         "0 reproduces v8.6. Two seeds: +0.015/+0.025 physical AP on real held-out clips, +0.07..0.09 on voice-over mixes")
    ap.add_argument("--relabel", type=Path, default=None,
                    help="jsonl of {uid, labels}: a model labeller's sounds; replaces the physical-sound targets of every row it covers")
    ap.add_argument("--relabel-rows", default="human_train,trigger,replay,human_val",
                    help="row sets --relabel applies to (human_test stays as people heard it)")
    ap.add_argument("--stems", type=Path, nargs="*", default=[],
                    help="stem manifests (stem_mixer.py): draw --stem-share of each batch as synthetic mixes with exact labels")
    ap.add_argument("--stem-share", type=float, default=0.0, help="share of each batch that is a stem mix (0: off, reproduces the run without it)")
    ap.add_argument("--stem-licences", default="", help="comma list: keep only stems / voice beds with these licence values")
    ap.add_argument("--stem-voice", type=float, default=0.5, help="P(a mix gets a voice bed from the voice-mix sources)")
    ap.add_argument("--stem-hard", action="store_true", help="harder, more varied stem mixes (MixConfig.hard): 1-5 sounds, voices up to 24 dB louder, room/mic colouring, look-alike sounds together")
    ap.add_argument("--stem-min-leaf-p", type=float, default=0.0, help="drop pool stems whose leaf head score is lower")
    ap.add_argument("--freeze-tower", action="store_true", help="baseline: train the head on frozen v7 embeddings")
    ap.add_argument("--mix", default="0.25,0.35,0.40", help="batch shares: human, trigger, replay")
    ap.add_argument("--gap-share", type=float, default=0.0, help="batch share for the rows file's 'gap' rows (two-labeller speech-gap windows)")
    ap.add_argument("--human-weight", type=float, default=3.0)
    ap.add_argument("--pos", type=float, default=0.9); ap.add_argument("--neg", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=48); ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimiser step (--batch is the micro-batch)")
    ap.add_argument("--max-vram-gb", type=float, default=0, help="cap this process's CUDA memory (0: no cap), for a shared GPU")
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--text-lr", type=float, default=5e-6); ap.add_argument("--clip-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=150); ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.rows_file and not (a.fused and a.humans and a.clips and a.trigger_manifest):
        ap.error("give --rows-file, or all of --fused --humans --clips --trigger-manifest")
    a.out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import ClapFeatureExtractor, ClapModel, ClapProcessor
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = "cuda"
    if a.max_vram_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    rows = load_rows_file(a.rows_file, a.human_weight) if a.rows_file else build_rows(a)
    if a.relabel:   # physical sounds from the labeller; vocal sounds and everything else stay as they were
        rl = {(r := json.loads(l))["uid"]: set(r["labels"]) for l in open(a.relabel, encoding="utf-8")}
        phy = [LABELS.index(c) for c in TRIGGERS]
        for k in a.relabel_rows.split(","):
            hit = 0
            for r in rows[k]:
                if r["uid"] not in rl: continue
                y, m = r["y"].copy(), r["m"].copy()
                for j in phy: y[j] = float(LABELS[j] in rl[r["uid"]]); m[j] = 1.0
                r["y"], r["m"] = y, m; hit += 1
            log(f"relabel {k}: {hit}/{len(rows[k])} rows")
    # voice-mix: ASMR sounds are often heard under a voice, but most labelled no-voice rows are clean; lay some over a voice
    # from another training recording (people's speech rows and replay rows that are speech with no physical sound)
    VOC = [LABELS.index(c) for c in ("breathing", "kissing", "oral sounds", "moaning", "whispering", "normal speech")]
    SPK = [LABELS.index(c) for c in ("whispering", "normal speech")]; SIL = LABELS.index("silence / room tone")
    PHY = [LABELS.index(c) for c in TRIGGERS]
    voices = [r for r in rows["human_train"] + rows["replay"] if max(r["y"][j] for j in SPK) >= 0.5 and max(r["y"][j] for j in PHY) < 0.5]
    log(f"voice-mix {a.voice_mix}: {len(voices)} voice sources")

    def lay_over_voice(x, r, rng_):
        v = voices[rng_.randrange(len(voices))]
        if rec_of(v["uid"]) == rec_of(r["uid"]): return x, r
        vx = load_clip(v["path"]); rms = lambda w: float(np.sqrt(np.mean(w ** 2))) + 1e-9
        g = rms(x) / rms(vx) * 10 ** (-rng_.uniform(-12.0, 6.0) / 20)
        mx = np.clip(x + vx * g, -1, 1).astype(np.float32); y = np.maximum(r["y"], v["y"]); ms, mv = r["m"] > 0, v["m"] > 0
        m = (((r["y"] >= 0.5) & ms) | ((v["y"] >= 0.5) & mv) | (ms & mv)).astype(np.float32); y[SIL] = 0.0; m[SIL] = 1.0
        return mx, {**r, "y": y, "m": m}
    train_sets = [rows["human_train"], rows["trigger"], rows["replay"]]
    mix = np.array([float(x) for x in a.mix.split(",")]); mix = mix / mix.sum()
    mixer = None
    if a.stems and a.stem_share > 0:
        # stem mixes: clean single sounds layered with a voice bed; labels known exactly. Stems from held-out recordings
        # (people's val/test) never enter: pool stems are checked against the same split as the people rows.
        from stem_mixer import StemMixer, MixConfig, read_jsonl
        lic = {x for x in a.stem_licences.split(",") if x} or None
        held = {rec_of(r["uid"]) for k in ("human_val", "human_test") for r in rows[k]}
        st = [r for r in read_jsonl(a.stems, lic) if rec_of(str(r.get("uid", ""))) not in held
              and (r.get("leaf_p") is None or r["leaf_p"] >= a.stem_min_leaf_p)]
        vb = [v for v in voices if lic is None or v.get("licence") in lic]
        mixer = StemMixer(st, vb, MixConfig.hard(p_voice=a.stem_voice) if a.stem_hard else MixConfig(p_voice=a.stem_voice))
        train_sets.append([{"uid": "stem-mix"}])
        mix = np.append(mix * (1 - a.stem_share), a.stem_share)
        log(f"stem mixes: {len(st)} stems over {len(mixer.leaves)} leaves, {len(vb)} voice beds, share {a.stem_share}")
    if a.gap_share > 0:
        held = {rec_of(r["uid"]) for k in ("human_val", "human_test") for r in rows[k]}
        gap = [r for r in rows["gap"] if rec_of(r["uid"]) not in held]
        if not gap: raise SystemExit("--gap-share needs 'gap' rows in --rows-file")
        train_sets.append(gap); mix = np.append(mix * (1 - a.gap_share), a.gap_share)
        log(f"gap rows: {len(gap)}, share {a.gap_share}")
    for i, s in enumerate(train_sets):
        if not s: mix[i] = 0
    mix = mix / mix.sum()

    proc = ClapProcessor.from_pretrained(a.base)
    model = ClapModel.from_pretrained(str(a.init)).to(dev)
    for mod in model.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)): mod.eval(); [p.requires_grad_(False) for p in mod.parameters()]
    if a.freeze_tower:
        for p in model.parameters(): p.requires_grad_(False)
    head = torch.nn.Linear(model.config.projection_dim, len(LABELS)).to(dev)
    if a.init_head: head.load_state_dict(torch.load(a.init / "head.pt", map_location=dev))
    fe = ClapFeatureExtractor.from_pretrained(a.base)
    fb = torch.from_numpy(np.asarray(fe.mel_filters_slaney, dtype=np.float32).T).to(dev)
    win = torch.hann_window(N_FFT, periodic=True, device=dev)

    def mels(x: "torch.Tensor") -> "torch.Tensor":
        spec = torch.stft(x, N_FFT, HOP, N_FFT, win, center=True, pad_mode="reflect", return_complex=True)
        mel = torch.einsum("mf,bft->btm", fb, spec.real ** 2 + spec.imag ** 2)
        return (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, :FRAMES, :]

    def augment(m: "torch.Tensor", rng: random.Random) -> "torch.Tensor":
        m = m + torch.empty(m.shape[0], 1, 1, device=dev).uniform_(-6, 6)          # gain jitter (dB)
        for i in range(m.shape[0]):
            f0 = rng.randrange(0, MELS - 6); m[i, :, f0:f0 + rng.randrange(1, 6)] = -100.0
            t0 = rng.randrange(0, FRAMES - 80); m[i, t0:t0 + rng.randrange(1, 80), :] = -100.0
        return m

    def audio_emb(x: "torch.Tensor", train: bool, rng=None) -> "torch.Tensor":
        m = mels(x)
        if train and rng is not None: m = augment(m, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.get_audio_features(input_features=m.unsqueeze(1), is_longer=torch.zeros(len(x), 1, dtype=torch.bool, device=dev))
        return torch.nn.functional.normalize(e.float(), dim=-1)

    tower = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": list(head.parameters()), "lr": a.head_lr, "weight_decay": 0.0}]
    if tower:
        groups += [{"params": [p for n, p in tower if not n.startswith("text_")], "lr": a.lr, "weight_decay": 0.01},
                   {"params": [p for n, p in tower if n.startswith("text_")], "lr": a.text_lr, "weight_decay": 0.01}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98)); base = [g["lr"] for g in groups]
    lr_mult = lambda s: s / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, a.max_steps - a.warmup))))

    q: Queue = Queue(maxsize=8); stop = threading.Event()

    def feeder(seed: int):
        rng = random.Random(seed)
        while not stop.is_set():
            picks = [train_sets[i][rng.randrange(len(train_sets[i]))] for i in np.random.default_rng(rng.randrange(1 << 30)).choice(len(train_sets), a.batch, p=mix)]
            xs, keep = [], []
            for r in picks:
                try:
                    if r["uid"] == "stem-mix":
                        x, info = mixer.mix(rng)
                        xs.append(x); keep.append({"uid": "stem-mix", "y": info["y"], "m": info["m"], "w": 1.0}); continue
                    x = load_clip(r["path"])
                    if a.voice_mix and voices and rng.random() < a.voice_mix and max(r["y"][j] for j in VOC) < 0.5: x, r = lay_over_voice(x, r, rng)
                    if not np.isfinite(x).all(): continue           # a bad decode must not reach the model
                    xs.append(x); keep.append(r)
                except Exception: continue
            if not keep: continue
            q.put((torch.from_numpy(np.stack(xs)).pin_memory(), keep))
    if not a.eval_only:
        for i in range(a.workers): threading.Thread(target=feeder, args=(a.seed * 100 + i,), daemon=True).start()

    @torch.no_grad()
    def predict(rs: list[dict]) -> np.ndarray:
        model.eval(); out = []
        for i in range(0, len(rs), 32):
            x = torch.from_numpy(np.stack([load_clip(r["path"]) for r in rs[i:i + 32]])).to(dev)
            out.append(torch.sigmoid(head(audio_emb(x, False) * 10.0)).cpu().numpy())
        model.train()
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def score(rs: list[dict], P: np.ndarray) -> dict:
        from sklearn.metrics import average_precision_score
        Y = np.stack([r["y"] for r in rs]) >= 0.5; M = np.stack([r["m"] for r in rs]) > 0
        aps = {}
        for j, c in enumerate(LABELS):
            k = M[:, j]
            if Y[k, j].sum() >= 3 and (~Y[k, j]).sum() >= 3: aps[c] = float(average_precision_score(Y[k, j], P[k, j]))
        pred = P >= 0.5
        tp = (pred & Y & M).sum(); fp = (pred & ~Y & M).sum(); fn = (~pred & Y & M).sum()
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return {"mAP": float(np.mean(list(aps.values()))) if aps else 0.0, "f1": 2 * prec * rec / max(1e-9, prec + rec),
                "precision": prec, "recall": rec, "ap": {c: round(v, 3) for c, v in aps.items()}}

    def evaluate(step: int, split: str = "val") -> float:
        rs = rows[f"human_{split}"]; P = predict(rs); s = score(rs, P)
        if a.save_preds:
            np.savez(a.out / f"preds_{split}.npz", uids=np.array([r["uid"] for r in rs]), P=P,
                     Y=np.stack([r["y"] for r in rs]), M=np.stack([r["m"] for r in rs]), labels=np.array(LABELS))
        log(f"EVAL {split} step={step} mAP={s['mAP']:.3f} F1={s['f1']:.3f} P={s['precision']:.2f} R={s['recall']:.2f} "
            f"| {' '.join(f'{c}={v:.2f}' for c, v in sorted(s['ap'].items()))}")
        with open(a.out / "eval.jsonl", "a") as fh: fh.write(json.dumps({"step": step, "split": split, **s}) + "\n")
        return s["mAP"]

    def save():
        d = a.out / "best"; d.mkdir(exist_ok=True)
        if not a.freeze_tower: model.save_pretrained(d); proc.save_pretrained(d)
        torch.save(head.state_dict(), d / "head.pt")
        json.dump({"labels": LABELS, "init": str(a.init), "frozen_tower": a.freeze_tower}, open(d / "v8_meta.json", "w"))

    def external():
        if not (a.external and a.external.exists()): return
        ext = [c for c in json.loads(a.external.read_text()) if EXT_MAP.get(c["label"], c["label"]) in LABELS]
        P = predict([{"path": c["wav"]} for c in ext]); tix = [LABELS.index(t) for t in TRIGGERS]
        hit, top, cnt = defaultdict(int), defaultdict(int), defaultdict(int)
        for c, p in zip(ext, P):
            t = EXT_MAP.get(c["label"], c["label"]); cnt[t] += 1; hit[t] += p[LABELS.index(t)] >= 0.5
            top[t] += TRIGGERS[int(np.argmax(p[tix]))] == t
        log("EXTERNAL " + " ".join(f"{t}: P>.5 {100 * hit[t] / cnt[t]:.0f}% top {100 * top[t] / cnt[t]:.0f}%" for t in cnt)
            + f" | overall top-trigger {100 * sum(top.values()) / max(1, sum(cnt.values())):.0f}%")

    if a.eval_only:          # the same yardstick for an existing checkpoint: today's held-out people, the external clips
        head.load_state_dict(torch.load(a.init / "head.pt", map_location=dev))
        evaluate(0, "val"); evaluate(0, "test"); external()
        log("EVAL_ONLY_DONE")
        return 0

    def micro_step(x, rs) -> float:
        x = x.to(dev, non_blocking=True)
        ae = audio_emb(x, True, rng)
        logits = head(ae * 10.0)
        Y = torch.from_numpy(np.stack([r["y"] for r in rs])).to(dev); M = torch.from_numpy(np.stack([r["m"] for r in rs])).to(dev)
        W = torch.tensor([r["w"] for r in rs], device=dev)[:, None]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, Y, reduction="none")
        loss = (bce * M * W).sum() / (M * W).sum()
        if a.clip_weight > 0 and not a.freeze_tower:
            # contrastive: each row with a positive label pairs with one of its labels' prompts (rows sharing it are positives)
            pos = [(i, rng.choice([LABELS[j] for j in range(len(LABELS)) if r["y"][j] >= 0.5 and r["m"][j] > 0]))
                   for i, r in enumerate(rs) if any(r["y"][j] >= 0.5 and r["m"][j] > 0 for j in range(len(LABELS)))]
            if len(pos) >= 2:
                idx = torch.tensor([i for i, _ in pos], device=dev); lab = [c for _, c in pos]
                t = proc(text=[rng.choice(prompts(c)) for c in lab], return_tensors="pt", padding=True).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16): te = model.get_text_features(**t)
                te = torch.nn.functional.normalize(te.float(), dim=-1); scale = model.logit_scale_a.exp().clamp(max=100)
                same = torch.tensor([[x == y for y in lab] for x in lab], dtype=torch.float32, device=dev)
                la = (scale * ae[idx] @ te.T).log_softmax(-1); lt = (scale * te @ ae[idx].T).log_softmax(-1)
                loss = loss + a.clip_weight * (-(la * same).sum(-1) / same.sum(-1) - (lt * same).sum(-1) / same.sum(-1)).mean() / 2
        if not torch.isfinite(loss): log("non-finite loss, batch skipped"); return 0.0   # never let one bad batch poison the weights
        (loss / a.accum).backward()
        return loss.item()

    best, step, t0, run, n = -1.0, 0, time.time(), 0.0, 0
    rng = random.Random(a.seed)
    model.train()
    while step < a.max_steps:
        for g, b in zip(opt.param_groups, base): g["lr"] = b * lr_mult(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum): run += micro_step(*q.get()) / a.accum
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0); opt.step()
        step += 1; n += 1
        if step % 50 == 0:
            log(f"step {step}/{a.max_steps} loss={run / n:.4f} {step / (time.time() - t0):.2f} it/s "
                f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"); run = n = 0
        if step % a.eval_every == 0 or step == a.max_steps:
            m = evaluate(step)
            if m > best: best = m; save(); log(f"saved best (val mAP={m:.3f}) step={step}")
    stop.set()
    # final: the best checkpoint on the untouched test people and on the external human-labelled trigger clips
    d = a.out / "best"
    if not a.freeze_tower: model = ClapModel.from_pretrained(str(d)).to(dev)
    head.load_state_dict(torch.load(d / "head.pt", map_location=dev))
    evaluate(step, "test")
    external()
    log("TRAIN_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
