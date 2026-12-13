#!/usr/bin/env python3
"""Fine-tune PANNs Cnn14_DecisionLevelMax into a nonverbal-sound detector for close-mic ASMR voices.

Weak (clip-level) labels, max-pooled over 0.32 s segments, so the model still gives per-frame scores for the vocal map.
Each new class head starts from the matching AudioSet rows, so epoch 0 == the stock detector (the baseline we beat).
Positives are mixed into quiet ASMR background (5-20 dB SNR) half the time, so laughs etc. are learnt in our domain.
A second head predicts EmoGator's 30 emotions from the pooled embedding (feeds Turbo's [happy]/[angry]/... tags later).

  python nvdet_train.py --manifest nvdet_manifest.jsonl --out nvdet_runs/r1 --epochs 8
"""
from __future__ import annotations
import argparse, json, math, os, random, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

CLASSES = ["laugh", "giggle", "chuckle", "scream", "shout", "crying", "sigh", "gasp", "breath", "cough", "sneeze", "burp",
           "throat", "sniff", "lipsmack", "whisper", "moan"]
AS_MAP = {"laugh": ["Laughter", "Belly laugh"], "giggle": ["Giggle", "Snicker"], "chuckle": ["Chuckle, chortle"],
          "scream": ["Screaming"], "shout": ["Shout", "Yell", "Bellow"], "crying": ["Crying, sobbing", "Whimper"], "sigh": ["Sigh"],
          "gasp": ["Gasp"], "breath": ["Breathing", "Pant"], "cough": ["Cough"], "sneeze": ["Sneeze"], "burp": ["Burping, eructation"],
          "throat": ["Throat clearing"], "sniff": ["Sniff"], "lipsmack": ["Lip smacking"], "whisper": ["Whispering"],
          "moan": ["Wail, moan", "Groan"]}
SR, CROP, NE = 32000, 5 * 32000, 30
C = len(CLASSES); CI = {c: i for i, c in enumerate(CLASSES)}


def load(r):
    return np.load(r["npy"], mmap_mode="r")


class DS(Dataset):
    def __init__(self, rows, bg, train, crop=CROP):
        self.rows, self.bg, self.train, self.L = rows, bg, train, crop   # eval: whole clip up to 30 s, zero-padded

    def __len__(self): return len(self.rows)

    def crop(self, y):
        L = self.L
        if len(y) >= L:
            s = random.randint(0, len(y) - L) if self.train else (len(y) - L) // 2
            return np.asarray(y[s:s + L], np.float32) / 32768
        out = np.zeros(L, np.float32); s = random.randint(0, L - len(y)) if self.train else 0
        out[s:s + len(y)] = np.asarray(y, np.float32) / 32768; return out

    def __getitem__(self, i):
        r = self.rows[i]; x = self.crop(load(r))
        tgt = np.zeros(C, np.float32); msk = np.zeros(C, np.float32)
        for c in r["pos"]: tgt[CI[c]] = 1
        for c in r["known"]: msk[CI[c]] = 1
        for c in r["pos"]: msk[CI[c]] = 1
        if self.train:
            x *= 10 ** (random.uniform(-12, 6) / 20)
            if self.bg and r["source"] != "asmr" and random.random() < 0.5:     # learn the sound inside quiet ASMR talk
                b = random.choice(self.bg); yb = self.crop(load(b))
                ps, pb = (x ** 2).mean() + 1e-9, (yb ** 2).mean() + 1e-9
                x = x + yb * math.sqrt(ps / pb / 10 ** (random.uniform(5, 20) / 10))
                bk = np.zeros(C, np.float32)
                for c in b["known"]: bk[CI[c]] = 1
                msk = msk * np.maximum(bk, tgt)
            peak = np.abs(x).max()
            if peak > 0.99: x = x / peak * 0.99
        return torch.from_numpy(x), torch.from_numpy(tgt), torch.from_numpy(msk), r["emo"]


class Det(nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        from panns_inference.models import Cnn14_DecisionLevelMax
        from panns_inference import labels
        m = Cnn14_DecisionLevelMax(sample_rate=SR, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
        m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"]); self.m = m
        self.head = nn.Linear(2048, C); self.emo = nn.Linear(2048, NE)
        with torch.no_grad():                                   # start each class from its AudioSet rows = the stock detector
            for c, names in AS_MAP.items():
                idx = [list(labels).index(n) for n in names if n in labels]
                if not idx: print("no AudioSet row for", c, "- starts untrained"); continue
                self.head.weight[CI[c]] = m.fc_audioset.weight[idx].mean(0); self.head.bias[CI[c]] = m.fc_audioset.bias[idx].max()

    def forward(self, wav):
        m = self.m
        x = m.logmel_extractor(m.spectrogram_extractor(wav)); x = m.bn0(x.transpose(1, 3)).transpose(1, 3)
        if self.training: x = m.spec_augmenter(x)
        for k, blk in enumerate([m.conv_block1, m.conv_block2, m.conv_block3, m.conv_block4, m.conv_block5, m.conv_block6]):
            x = F.dropout(blk(x, pool_size=(2, 2) if k < 5 else (1, 1), pool_type="avg"), p=0.2, training=self.training)
        x = x.mean(3); x = F.max_pool1d(x, 3, 1, 1) + F.avg_pool1d(x, 3, 1, 1)
        x = F.dropout(x, p=0.5, training=self.training).transpose(1, 2)
        h = F.dropout(F.relu_(m.fc1(x)), p=0.5, training=self.training)       # (B, T/32, 2048)
        seg = self.head(h)                                                      # segment logits, 0.32 s each
        emb = h.max(1).values + h.mean(1)
        return seg, self.emo(emb)


def clip_prob(seg): return torch.sigmoid(seg).max(1).values


@torch.no_grad()
def evaluate(model, rows, dev, bs=8):
    from sklearn.metrics import average_precision_score
    model.eval(); P, T, M, E, EP = [], [], [], [], []
    ds = DS(rows, [], False, crop=30 * SR)
    for i in range(0, len(rows), bs):
        b = [ds[j] for j in range(i, min(i + bs, len(rows)))]
        x = torch.stack([t[0] for t in b]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): seg, emo = model(x)
        P.append(clip_prob(seg.float()).cpu()); T.append(torch.stack([t[1] for t in b])); M.append(torch.stack([t[2] for t in b]))
        E += [t[3] for t in b]; EP.append(emo.float().argmax(1).cpu())
    P, T, M = torch.cat(P).numpy(), torch.cat(T).numpy(), torch.cat(M).numpy(); EP = torch.cat(EP).numpy(); E = np.array(E)
    res = {}
    for c in CLASSES:
        k = CI[c]; sel = M[:, k] > 0
        if sel.sum() and T[sel, k].sum() >= 5 and (1 - T[sel, k]).sum() >= 5:
            y, p = T[sel, k], P[sel, k]
            res[c] = {"ap": round(float(average_precision_score(y, p)), 3), "n_pos": int(y.sum()),
                      "recall@0.5": round(float((p[y == 1] >= 0.5).mean()), 3), "fpr@0.5": round(float((p[y == 0] >= 0.5).mean()), 3)}
    e = E >= 0
    if e.sum(): res["_emotion_acc"] = round(float((EP[e] == E[e]).mean()), 3)
    res["_mean_ap"] = round(float(np.mean([v["ap"] for k, v in res.items() if not k.startswith("_")])), 3)
    model.train(); return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", default=os.path.expanduser("~/panns_data/Cnn14_DecisionLevelMax.pth")); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--epoch-size", type=int, default=20000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); dev = "cuda"
    torch.manual_seed(0); random.seed(0)
    rows = [json.loads(l) for l in open(a.manifest)]
    tr = [r for r in rows if r["split"] == "train"]; va = [r for r in rows if r["split"] == "val"]
    bg = [r for r in tr if r["source"] == "asmr"]
    freq = {c: sum(1 for r in tr if c in r["pos"]) for c in CLASSES}
    def w(r):                                                    # rare classes up, every source still seen
        if r["pos"]: return max(1 / math.sqrt(max(freq[c], 1)) for c in r["pos"]) * 30
        return {"asmr": 1.0, "asmr_pseudo": 1.5, "disfluency": 0.6, "emogator": 0.15, "fsd50k": 0.5, "coswara": 0.3}.get(r["source"], 0.5)
    sampler = WeightedRandomSampler([w(r) for r in tr], a.epoch_size, replacement=True)
    dl = DataLoader(DS(tr, bg, True), batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True, persistent_workers=True)
    model = Det(a.ckpt).to(dev)
    log = open(a.out / "log.jsonl", "a")
    base = evaluate(model, va, dev); print("epoch 0 (stock detector):", json.dumps(base), flush=True)
    log.write(json.dumps({"epoch": 0, **base}) + "\n"); log.flush()
    heads = list(model.head.parameters()) + list(model.emo.parameters())
    opt = torch.optim.AdamW([{"params": model.m.parameters(), "lr": a.lr}, {"params": heads, "lr": a.lr * 10}], weight_decay=1e-4)
    steps = a.epochs * (a.epoch_size // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 10], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=False); best = base["_mean_ap"]; step = 0
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        for x, tgt, msk, emo in dl:
            x, tgt, msk, emo = x.to(dev), tgt.to(dev), msk.to(dev), emo.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16): seg, el = model(x)
            p = clip_prob(seg.float()).clamp(1e-6, 1 - 1e-6)
            bce = (F.binary_cross_entropy(p, tgt, reduction="none") * msk).sum() / msk.sum().clamp(min=1)
            e = emo >= 0
            ce = F.cross_entropy(el.float()[e], emo[e]) if e.any() else torch.zeros((), device=dev)
            loss = bce + 0.3 * ce
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); step += 1
        res = evaluate(model, va, dev)
        print(f"epoch {ep} loss {tot / (a.epoch_size // a.bs):.4f} {time.time() - t0:.0f}s:", json.dumps(res), flush=True)
        log.write(json.dumps({"epoch": ep, **res}) + "\n"); log.flush()
        if res["_mean_ap"] > best:
            best = res["_mean_ap"]; torch.save({"head": model.state_dict(), "classes": CLASSES, "epoch": ep, "val": res}, a.out / "best.pt")
    print("TRAIN_DONE best mean AP", best, "vs stock", base["_mean_ap"], flush=True)


if __name__ == "__main__": main()
