#!/usr/bin/env python3
"""T2A v2 decoder test: fine-tune Chatterbox's S3Gen flow (S3 tokens -> mel, conditional flow matching) on cleaned
ASMR speech (clean_speech_v2.py "win" rows: cleaned 24 kHz mel, tokens, CAMPPlus x-vector).

Why: the 2026-10-30 A/B found the hiss between words comes from S3Gen and the reference clip, not from the T3
fine-tune. S3Gen was trained on read speech with room noise; here it sees thousands of creators' whispered and soft
speech with true silence between phrases (DeepFilterNet3-cleaned, VNR-screened), so the mel it predicts for a gap is
a quiet gap. The HiFT vocoder, tokenizer and speaker encoder stay frozen.

Objective: CosyVoice's (CausalMaskedDiffWithXvec.compute_loss): a random prefix of the target mel (half the time, up
to 30%) is the prompt condition, as the reference mel is at inference; CFG dropout 0.2. Eval loss is on held-out
creators with fixed noise, so checkpoints are comparable.

  python train_s3gen_flow.py --data D:/t2a/t2av2/data --out D:/t2a/t2av2/flow --steps 3000
"""
from __future__ import annotations
import argparse, glob, math, random, sys, time, zlib
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_speech_v2 import FinalScreen, is_eval_creator, log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--frame-budget", type=int, default=4000, help="mel frames (50/s) per batch")
    ap.add_argument("--max-frames", type=int, default=1000, help="longer windows are randomly cropped to this (20 s)")
    ap.add_argument("--min-clean-vnr", type=float, default=45.0)
    ap.add_argument("--min-raw-vnr", type=float, default=20.0, help="skip windows the enhancer had to rescue: they carry its artifacts")
    ap.add_argument("--train", default="flow", choices=["flow", "decoder"], help="whole flow, or only the CFM estimator")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vram-gb", type=float, default=0, help="cap this process's CUDA memory (the card is shared)")
    ap.add_argument("--max-shards", type=int, default=0, help="smoke test: load only N shards")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed)
    if a.vram_gb: torch.cuda.set_per_process_memory_fraction(a.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)

    rows, skipped, screen = [], 0, FinalScreen()
    for f in sorted(glob.glob(str(a.data / "shard_*.pt")))[: a.max_shards or None]:
        for r in torch.load(f, weights_only=False):
            if r["kind"] != "win" or r.get("mel") is None or not screen(r["uid"], r["text"]): continue
            if r["clean_vnr"] < a.min_clean_vnr or r["raw_vnr"] < a.min_raw_vnr: skipped += 1; continue
            n = min(len(r["speech"]), r["mel"].shape[1] // 2)
            if n < 25: continue
            rows.append({"tok": r["speech"][:n].long(), "mel": r["mel"][:, : 2 * n], "xvec": r["xvec"].float(), "creator": r["creator"]})
    ev = [r for r in rows if is_eval_creator(r["creator"])][:300]
    tr = [r for r in rows if not is_eval_creator(r["creator"])]
    log(f"windows: train {len(tr)} ({sum(r['tok'].numel() for r in tr) / 25 / 3600:.1f} h, {len({r['creator'] for r in tr})} creators), "
        f"eval {len(ev)} (held-out creators); skipped {skipped} below the VNR bars, {screen.dropped} by the final content screen")

    from chatterbox.tts import ChatterboxTTS
    from chatterbox.models.s3gen.utils.mask import make_pad_mask
    tts = ChatterboxTTS.from_pretrained("cuda")
    del tts.t3, tts.ve; torch.cuda.empty_cache()
    flow = tts.s3gen.flow
    cfm = flow.decoder
    for p in tts.s3gen.parameters(): p.requires_grad_(False)
    train_mod = flow if a.train == "flow" else cfm.estimator
    for p in train_mod.parameters(): p.requires_grad_(True)
    params = [p for p in flow.parameters() if p.requires_grad]
    log(f"trainable: {sum(p.numel() for p in params) / 1e6:.1f}M ({a.train})")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * min(1.0, s / a.steps))))

    def crop(r):
        n = len(r["tok"]); m = a.max_frames // 2
        if n <= m: return r["tok"], r["mel"]
        s = random.randint(0, n - m); return r["tok"][s:s + m], r["mel"][:, 2 * s: 2 * (s + m)]

    def batches(rs, shuffle=True):
        rs = sorted(rs, key=lambda r: min(len(r["tok"]), a.max_frames // 2))
        out, cur, width = [], [], 0
        for r in rs:
            w = max(width, 2 * min(len(r["tok"]), a.max_frames // 2))
            if cur and w * (len(cur) + 1) > a.frame_budget: out.append(cur); cur, w = [], 2 * min(len(r["tok"]), a.max_frames // 2)
            cur.append(r); width = w
        if cur: out.append(cur)
        if shuffle: random.shuffle(out)
        return out

    def loss_of(b, gen=None):
        dev = "cuda"
        toks, mels = zip(*[crop(r) for r in b])
        tl = torch.tensor([len(t) for t in toks], device=dev); T = int(tl.max())
        tok = torch.zeros(len(b), T, dtype=torch.long, device=dev)
        feat = torch.full((len(b), 80, 2 * T), math.log(1e-5), device=dev)      # pad = the mel of silence
        for i, (t, m) in enumerate(zip(toks, mels)): tok[i, :len(t)] = t.to(dev); feat[i, :, : m.shape[1]] = m.to(dev).float()
        emb = flow.spk_embed_affine_layer(F.normalize(torch.stack([r["xvec"] for r in b]).to(dev), dim=1))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mask_t = (~make_pad_mask(tl)).float().unsqueeze(-1)
            h, _ = flow.encoder(flow.input_embedding(tok) * mask_t, tl)
            h = flow.encoder_proj(h)                                               # (B, 2T, 80)
        h = h.float()[:, : 2 * T].transpose(1, 2)
        fl = 2 * tl
        cond = torch.zeros_like(feat)
        rnd = random.Random(0) if gen is not None else random
        for i, j in enumerate(fl.tolist()):
            if rnd.random() < 0.5: continue
            k = rnd.randint(0, int(0.3 * j)); cond[i, :, :k] = feat[i, :, :k]
        mask = (~make_pad_mask(fl, max_len=2 * T)).unsqueeze(1).float()
        B = len(b)
        t = torch.rand(B, 1, 1, device=dev, generator=gen)
        t = 1 - torch.cos(t * 0.5 * math.pi)
        z = torch.randn(feat.shape, device=dev, generator=gen)
        y = (1 - (1 - cfm.sigma_min) * t) * z + t * feat
        u = feat - (1 - cfm.sigma_min) * z
        if gen is None and cfm.training_cfg_rate > 0:
            keep = (torch.rand(B, device=dev) > cfm.training_cfg_rate).float()
            h = h * keep.view(-1, 1, 1); emb = emb * keep.view(-1, 1); cond = cond * keep.view(-1, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = cfm.estimator(y, mask, h, t.view(-1), emb, cond)
        pred = pred.float()
        return F.mse_loss(pred * mask, u * mask, reduction="sum") / (mask.sum() * 80)

    ev_b = batches(ev, shuffle=False)

    def evaluate():
        flow.eval(); g = torch.Generator(device="cuda"); g.manual_seed(1234); ls = []
        with torch.no_grad():
            for b in ev_b: ls.append(float(loss_of(b, g)))
        flow.train(); return sum(ls) / max(1, len(ls))

    def save(path: Path, step: int, el: float):
        from safetensors.torch import save_file
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in flow.state_dict().items()}, str(path / "flow.safetensors"),
                  metadata={"step": str(step), "eval_loss": f"{el:.5f}", "base": "ResembleAI/chatterbox s3gen.flow"})
        log(f"  saved {path}")

    base = evaluate(); log(f"EVAL step 0 (base S3Gen) held-out loss {base:.5f}")
    best, step, run, t0, ooms = base, 0, [], time.time(), 0
    flow.train()
    if a.train == "decoder": flow.encoder.eval()
    while step < a.steps:
        for b in batches(tr):
            if step >= a.steps: break
            loss = None
            try:
                loss = loss_of(b); opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); ooms = 0
            except torch.OutOfMemoryError:
                # the traceback pins the failed graph: drop it before emptying the cache, or every later batch fails too
                del loss; opt.zero_grad(set_to_none=True); import gc; gc.collect(); torch.cuda.empty_cache()
                ooms += 1; log(f"  OOM ({len(b)} windows), batch skipped")
                if ooms >= 20: raise SystemExit("20 OOMs in a row: lower --frame-budget")
                continue
            step += 1; run.append(float(loss))
            if step % 50 == 0:
                log(f"step {step}/{a.steps} loss {sum(run) / len(run):.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"({(time.time() - t0) / 60:.0f} min, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)"); run = []
            if step % a.eval_every == 0:
                el = evaluate(); log(f"EVAL step {step} held-out loss {el:.5f} (base {base:.5f})")
                if el < best: best = el; save(a.out / "best", step, el)
    el = evaluate(); log(f"EVAL final held-out loss {el:.5f} (base {base:.5f}, best {min(best, el):.5f})")
    if el < best: save(a.out / "best", step, el)
    log("FLOW_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
