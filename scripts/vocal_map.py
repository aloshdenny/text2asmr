#!/usr/bin/env python3
"""Vocal map: for every recording, WHERE each human non-speech vocalisation happens and HOW the voice moves (pitch,
loudness), so each creator's laughs, giggles, screams, moans, breaths... can be found, counted and trained on.

Per recording (fetched from the Hub, decoded to 32 kHz mono, deleted after):
  events : PANNs Cnn14_DecisionLevelMax sound-event detection (AudioSet, 100 frames/s). Frames of the human-voice
           classes below are thresholded (--thr), merged across gaps < 0.3 s, kept if >= 0.15 s:
           {"cls", "start", "end", "peak", "mean"}. Child/baby classes are not exported.
  voice  : over frames where AudioSet "Speech" or "Whispering" or any vocal class is on — pitch (torchcrepe tiny, 10 ms,
           periodicity >= 0.5) percentiles 5/25/50/75/95 in Hz, loudness (100 ms RMS, dBFS) percentiles, and per-class
           loudness peaks (how loud the creator laughs / screams vs talks).
One json row per recording -> <out>/vocal_map.<shard>.jsonl; a rerun skips recordings already in it.

  python vocal_map.py --list recs.txt --out D:/t2a/vocal_map --shard 0/4         (recs.txt: "repo<TAB>path" per line)
  python vocal_map.py --files a.m4a b.m4a --out ./vm                              (local test)
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile, time, threading, queue
from pathlib import Path
import numpy as np, torch

VOCAL = ["Speech", "Whispering", "Shout", "Bellow", "Whoop", "Yell", "Battle cry", "Screaming", "Laughter", "Giggle", "Snicker",
         "Belly laugh", "Chuckle, chortle", "Crying, sobbing", "Whimper", "Wail, moan", "Sigh", "Humming", "Groan", "Grunt",
         "Breathing", "Wheeze", "Snoring", "Gasp", "Pant", "Snort", "Cough", "Throat clearing", "Sneeze", "Sniff", "Hiccup",
         "Burping, eructation", "Gargling", "Chewing, mastication", "Biting", "Singing", "Yodeling", "Chant", "Whistling",
         "Growling", "Roar", "Hiss", "Purr", "Lip smacking"]
SR = 32000


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def decode(path: str) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def segments(on: np.ndarray, fps: int, gap=0.3, min_len=0.15):
    idx = np.flatnonzero(on)
    if not len(idx): return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap * fps: out.append((s, p + 1)); s = i
        p = i
    out.append((s, p + 1))
    return [(a, b) for a, b in out if (b - a) / fps >= min_len]


class Mapper:
    def __init__(self, device, thr, det_ckpt=None, det_thr=0.5):
        from panns_inference import SoundEventDetection, labels
        self.sed = SoundEventDetection(checkpoint_path=None, device=device)
        self.labels = list(labels); self.thr = thr; self.device = device
        self.cls = [(c, self.labels.index(c)) for c in VOCAL if c in self.labels]
        import torchcrepe; self.crepe = torchcrepe
        self.det = None
        if det_ckpt:                       # nonverbal detector fine-tuned for ASMR (nvdet_train.py): its events replace AudioSet's
            sys.path.insert(0, str(Path(__file__).parent)); from nvdet_train import Det, CLASSES
            ck = torch.load(det_ckpt, map_location="cpu"); self.det = Det(os.path.expanduser("~/panns_data/Cnn14_DecisionLevelMax.pth"))
            self.det.load_state_dict(ck["head"]); self.det.to(device).eval(); self.det_cls = ck["classes"]; self.det_thr = det_thr

    def run(self, y: np.ndarray) -> dict:
        chunk = SR * 600; frames = []
        for i in range(0, len(y), chunk):
            seg = y[i: i + chunk]
            if len(seg) < SR: break
            fw = self.sed.inference(seg[None])                       # (1, T, 527) at 100 fps
            frames.append(fw[0][: len(seg) // (SR // 100)])
        if not frames: return {"dur": len(y) / SR, "events": []}
        fw = np.concatenate(frames); fps = 100
        events = []
        if self.det is not None:
            nv = []
            with torch.no_grad():
                for i in range(0, len(y), SR * 60):
                    seg = y[i: i + SR * 60]
                    if len(seg) < SR // 2: break
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                        lg, _ = self.det(torch.from_numpy(np.ascontiguousarray(seg))[None].to(self.device))
                    nv.append(np.repeat(torch.sigmoid(lg.float())[0].cpu().numpy(), 32, axis=0)[: len(seg) // (SR // 100)])
            nv = np.concatenate(nv) if nv else np.zeros((0, len(self.det_cls)))
            if len(nv) < len(fw): nv = np.pad(nv, ((0, len(fw) - len(nv)), (0, 0)))
            nv = nv[: len(fw)]
            for k, c in enumerate(self.det_cls):
                for a0, b0 in segments(nv[:, k] >= self.det_thr, fps, gap=0.35):
                    events.append({"cls": c, "start": round(a0 / fps, 2), "end": round(b0 / fps, 2), "peak": round(float(nv[a0:b0, k].max()), 3),
                                   "mean": round(float(nv[a0:b0, k].mean()), 3)})
        for c, j in self.cls:
            if c == "Speech" or self.det is not None: continue
            for a, b in segments(fw[:, j] >= self.thr, fps):
                events.append({"cls": c, "start": round(a / fps, 2), "end": round(b / fps, 2), "peak": round(float(fw[a:b, j].max()), 3),
                               "mean": round(float(fw[a:b, j].mean()), 3)})
        events.sort(key=lambda e: e["start"])
        # per-second max of every non-speech vocal class (0-255), so thresholds can be re-picked later without another pass
        T = len(fw) // fps
        if T:
            sec = fw[: T * fps].reshape(T, fps, -1).max(1)
            grid = {}                                                # sparse: [second, score 0-255] where score >= 0.05
            if self.det is not None:
                nsec = nv[: T * fps].reshape(T, fps, -1).max(1)
                for k, c in enumerate(self.det_cls):
                    s_ = np.flatnonzero(nsec[:, k] >= 0.1)
                    if len(s_): grid["nv:" + c] = [[int(i), int(round(nsec[i, k] * 255))] for i in s_]
            for c, j in self.cls:
                if c in ("Speech", "Whispering") or self.det is not None: continue
                s = np.flatnonzero(sec[:, j] >= 0.05)
                if len(s): grid[c] = [[int(i), int(round(sec[i, j] * 255))] for i in s]
        else: grid = {}
        # loudness, 100 ms frames
        hop = SR // 10; n = len(y) // hop
        db = 20 * np.log10(np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
        sp = fw[:: 10][:n, self.labels.index("Speech")] >= 0.3
        wh = fw[:: 10][:n, self.labels.index("Whispering")] >= 0.3
        voice = sp | wh
        pct = lambda v: [round(float(x), 1) for x in np.percentile(v, [5, 25, 50, 75, 95])] if len(v) > 20 else None
        out = {"dur": round(len(y) / SR, 1), "events": events, "speech_s": round(float(sp.sum()) / 10, 1), "whisper_s": round(float(wh.sum()) / 10, 1),
               "loud_voice_db": pct(db[voice]), "loud_all_db": pct(db), "sec_scores": grid}
        cls_loud = {}
        for e in events:
            a, b = int(e["start"] * 10), max(int(e["end"] * 10), int(e["start"] * 10) + 1)
            cls_loud.setdefault(e["cls"], []).append(float(db[a:b].max()) if b <= n else None)
        out["cls_peak_db"] = {c: round(float(np.median([v for v in vs if v is not None])), 1) for c, vs in cls_loud.items() if any(v is not None for v in vs)}
        # pitch on voiced speech frames: take up to 120 s of speech (spread over the recording) to bound cost
        vi = np.flatnonzero(voice)
        if len(vi) > 50:
            pick = vi[np.linspace(0, len(vi) - 1, min(len(vi), 1200)).astype(int)]
            y16 = torch.from_numpy(np.concatenate([y[i * hop: (i + 1) * hop] for i in pick])[None])
            import torchaudio.functional as AF
            y16 = AF.resample(y16, SR, 16000).to(self.device)
            f0, per = self.crepe.predict(y16, 16000, 160, 65, 1100, "tiny", return_periodicity=True, batch_size=2048, device=self.device)
            f0 = f0[0].cpu().numpy(); per = per[0].cpu().numpy()
            out["f0_hz"] = pct(f0[per >= 0.5]); out["voiced_frac"] = round(float((per >= 0.5).mean()), 2)
        return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", type=Path); ap.add_argument("--files", nargs="*")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--shard", default="0/1"); ap.add_argument("--thr", type=float, default=0.15)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--fetchers", type=int, default=1, help="parallel download threads (a single HF stream is ~3 MB/s)")
    ap.add_argument("--det", help="nvdet best.pt: use the fine-tuned nonverbal detector for events"); ap.add_argument("--det-thr", type=float, default=0.5)
    ap.add_argument("--tmp", type=Path, default=Path(tempfile.gettempdir()) / "vocal_map_dl")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); a.tmp.mkdir(parents=True, exist_ok=True)
    k, ns = map(int, a.shard.split("/")); outp = a.out / f"vocal_map.{k}of{ns}.jsonl"
    done = set()
    if outp.exists():
        for l in open(outp):
            try: d = json.loads(l); done.add((d["repo"], d["path"]))
            except Exception: pass
    if a.files: items = [("local", f) for f in a.files]
    else: items = [tuple(l.rstrip("\n").split("\t")[:2]) for i, l in enumerate(open(a.list)) if i % ns == k and l.strip()]
    items = [it for it in items if it not in done]
    log(f"shard {a.shard}: {len(items)} recordings to map ({len(done)} done)")
    m = Mapper(a.device, a.thr, a.det, a.det_thr); q: queue.Queue = queue.Queue(a.prefetch)

    def fetch(mine):
        from huggingface_hub import hf_hub_download
        for repo, path in mine:
            try:
                if repo == "local": q.put((repo, path, decode(path), None)); continue
                for i in range(5):
                    try: f = hf_hub_download(repo, path, repo_type="dataset", local_dir=str(a.tmp)); break
                    except Exception as e:
                        if i == 4: raise
                        time.sleep(20 * (i + 1))
                y = decode(f); os.remove(f); q.put((repo, path, y, None))
            except Exception as e: q.put((repo, path, None, f"{type(e).__name__}: {str(e)[:120]}"))
        q.put(None)
    nf = max(1, a.fetchers)
    for j in range(nf): threading.Thread(target=fetch, args=(items[j::nf],), daemon=True).start()
    n, t0, aud, live = 0, time.time(), 0.0, nf
    with open(outp, "a") as fo:
        while live:
            it = q.get()
            if it is None: live -= 1; continue
            repo, path, y, err = it
            row = {"repo": repo, "path": path}
            if err or y is None or len(y) < SR: row["error"] = err or "empty"
            else:
                try: row.update(m.run(y)); aud += len(y) / SR
                except Exception as e: row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
            fo.write(json.dumps(row, ensure_ascii=False) + "\n"); fo.flush(); n += 1
            if n % 25 == 0: log(f"{n}/{len(items)} recordings, {aud / 3600:.1f} h audio, {aud / max(time.time() - t0, 1):.0f}x realtime")
    log(f"VOCAL_MAP_DONE {n}")


if __name__ == "__main__": main()
