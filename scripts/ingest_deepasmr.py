#!/usr/bin/env python3
"""T2A v9-base data, pod side: DeepASMR-DB English utterances -> Opus windows + S3 tokens + measurements.

Streams Leying/DeepASMR-dataset parquet shards (741 rows each up to shard 420, 740 after; metadata order; English is shards 31-499) one at a time
and deletes each after use. Only utterances that screen_deepasmr.py kept are read (the screen file is the only way in),
and only utterances of 0.5-20 s.

Per kept utterance:
  * audio: mono, 24 kHz Ogg/Opus (~40 kbps), as published (no trimming), into one tar per parquet shard (speech/en/audio/*.tar)
  * S3 speech tokens (25 Hz) of the 16 kHz audio with leading / trailing silence capped at --edge-cap-s each side,
    plus the voice-encoder speaker embedding of its run of <= 8 consecutive utterances (Chatterbox's own models)
  * measurements (all 20 ms frames on the 16 kHz mono mix):
      voice_db  p95 frame level (dBFS); floor_db p10; vnr_db = voice - floor
      voiced_frac  share of speech frames (within 30 dB of voice_db) whose normalised autocorrelation peak over 70-400 Hz
                   lags is >= 0.45: periodic = voiced. A whisper is mostly aperiodic. (pYIN, voicing.py, is ~50x slower;
                   --calibrate compares the two on a sample)
      lead_s / tail_s  silence kept before the first / after the last speech frame (after the cap)
      gaps  internal pauses >= 0.6 s: [start_s, end_s, share of the speech time before the gap]
      start_rel_db / end_rel_db  level of the first / last 60 ms against voice_db (a cut word ends near 0)
  * silence_tokens.pt: the S3 tokens of 4 s of -70 dBFS noise, for the pauses finalize_deepasmr.py inserts
finalize_deepasmr.py turns these into delivery tags, pause tags, the manifest and the T3 training rows.

  python ingest_deepasmr.py --screen deepasmr_screen.jsonl --out /workspace/v9 [--shards 31-499] [--calibrate 300]
Run it in a restart loop (until ...; do sleep 5; done): it exits with code 3 when downloads stall and resumes by shard.
"""
from __future__ import annotations
import argparse, io, json, os, queue, sys, tarfile, threading, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = "Leying/DeepASMR-dataset"
# shards 0-420 have 741 rows, 421-499 have 740 (370,421 rows in all): metadata row of shard s's first row
def shard_base(s: int) -> int: return 741 * s - max(0, s - 421)
def shard_rows(s: int) -> int: return 741 if s < 421 else 740
SR16, SR24, HOP = 16000, 24000, 320
SPEECH_MARGIN_DB = 30.0


def log(m): print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def frames(x: np.ndarray, n: int = 640) -> np.ndarray:
    """(frames, n) windows centred every HOP samples."""
    pad = np.pad(x, (n // 2, n // 2))
    k = 1 + (len(pad) - n) // HOP
    idx = np.arange(n)[None, :] + HOP * np.arange(k)[:, None]
    return pad[idx]


def periodicity(fr: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation peak per frame over lags 40-228 samples (400-70 Hz at 16 kHz)."""
    fr = fr - fr.mean(1, keepdims=True)
    fr = fr * np.hanning(fr.shape[1])[None]
    spec = np.fft.rfft(fr, 2 * fr.shape[1])
    ac = np.fft.irfft(np.abs(spec) ** 2)[:, : fr.shape[1]]
    # unbias for the window overlap so long lags are not penalised
    w = np.hanning(fr.shape[1]); wac = np.correlate(w, w, "full")[fr.shape[1] - 1:]
    ac = ac / np.maximum(wac[None], 1e-3) * wac[0]
    return ac[:, 40:229].max(1) / np.maximum(ac[:, 0], 1e-12)


def measure(x16: np.ndarray) -> dict:
    fr = frames(x16)
    db = 10 * np.log10((fr[:, 160:480] ** 2).mean(1) + 1e-12)       # 20 ms energy at the frame centre
    voice = float(np.percentile(db, 95)); floor = float(np.percentile(db, 10))
    sp = db > voice - SPEECH_MARGIN_DB
    per = periodicity(fr[sp]) if sp.any() else np.zeros(0)
    t = HOP / SR16
    idx = np.flatnonzero(sp)
    lead = idx[0] * t if len(idx) else 0.0; tail = (len(db) - 1 - idx[-1]) * t if len(idx) else 0.0
    gaps = []
    if len(idx) > 1:
        d = np.diff(idx)
        tot = len(idx)
        for j in np.flatnonzero(d * t >= 0.6):
            gaps.append([round(idx[j] * t, 2), round(idx[j + 1] * t, 2), round((j + 1) / tot, 3)])
    return {"voice_db": round(voice, 1), "floor_db": round(floor, 1), "vnr_db": round(voice - floor, 1),
            # level of the first / last 60 ms against voice_db: DeepASMR cuts tight, and about half the utterances end
            # within 15 dB of the voice (a word cut before its decay). finalize_deepasmr.py only ends packs on clean ends
            "start_rel_db": round(float(db[:3].max() - voice), 1), "end_rel_db": round(float(db[-3:].max() - voice), 1),
            "voiced_frac": round(float((per >= 0.45).mean()) if len(per) else 0.0, 3),
            "lead_raw_s": round(lead, 2), "tail_raw_s": round(tail, 2), "speech_s": round(len(idx) * t, 2), "gaps": gaps}


def opus(x24: np.ndarray, kbps: int = 40) -> bytes:
    """Ogg/Opus through PyAV's libopus at complexity 5: ~10x faster than libsndfile's encoder at the same ~40 kbps."""
    import av
    buf = io.BytesIO(); c = av.open(buf, "w", format="ogg")
    st = c.add_stream("libopus", rate=SR24); st.bit_rate = kbps * 1000; st.layout = "mono"
    st.options = {"compression_level": "5", "application": "audio"}
    fr = av.AudioFrame.from_ndarray(x24.astype(np.float32)[None], format="flt", layout="mono"); fr.sample_rate = SR24
    for pk in st.encode(fr): c.mux(pk)
    for pk in st.encode(None): c.mux(pk)
    c.close()
    return buf.getvalue()


def cpu_quota() -> int:
    """Cores this container may use (the pod reports the host's 96; its cgroup allows ~10)."""
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max": return max(2, int(int(q) / int(per)))
    except Exception: pass
    return os.cpu_count() or 4


def work(item):
    """CPU side for one utterance: decode, mono, resample, measure, cap edge silence, Opus."""
    uid, wav_bytes, edge_cap = item
    import soundfile as sf, soxr
    try:
        y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
        y = y.mean(1)
        x16 = soxr.resample(y, sr, SR16).astype(np.float32); x24 = soxr.resample(y, sr, SR24).astype(np.float32)
        m = measure(x16)
        lead, tail = min(m["lead_raw_s"], edge_cap), min(m["tail_raw_s"], edge_cap)
        a = int(round((m["lead_raw_s"] - lead) * SR16)); b = len(x16) - int(round((m["tail_raw_s"] - tail) * SR16))
        m.update(lead_s=round(lead, 2), tail_s=round(tail, 2), dur=round(len(y) / sr, 3), src_sr=sr)
        m["gaps"] = [[round(s - a / SR16, 2), round(e - a / SR16, 2), f] for s, e, f in m["gaps"]]
        peak = float(np.abs(x24).max()) or 1.0
        return uid, x16[a:b], opus(x24 / max(1.0, peak)), m, None
    except Exception as e:
        return uid, None, None, None, f"{type(e).__name__}: {str(e)[:120]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", type=Path, required=True, help="screen_deepasmr.py output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", default="31-499")
    ap.add_argument("--edge-cap-s", type=float, default=1.5)
    ap.add_argument("--max-s", type=float, default=20.0)
    ap.add_argument("--min-s", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=0, help="0 = the cgroup CPU quota")
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--calibrate", type=int, default=0, help="also run voicing.py's pYIN on N utterances (stats only)")
    a = ap.parse_args()
    a.workers = a.workers or cpu_quota()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    import torch
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    lo, hi = map(int, a.shards.split("-"))
    keep = {}
    for l in a.screen.open(encoding="utf-8"):
        r = json.loads(l)
        if r["keep"]: keep[r["idx"]] = r
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "audio").mkdir(exist_ok=True); (a.out / "tok").mkdir(exist_ok=True)
    done = {int(l) for l in open(a.out / "done_shards.txt")} if (a.out / "done_shards.txt").exists() else set()
    todo = [s for s in range(lo, hi + 1) if s not in done and any(i in keep for i in range(shard_base(s), shard_base(s) + shard_rows(s)))]
    log(f"{len(keep)} screened-in utterances; {len(todo)} shards to do ({len(done)} done)")

    from chatterbox.tts import ChatterboxTTS
    tts = ChatterboxTTS.from_pretrained("cuda")
    del tts.t3; torch.cuda.empty_cache()
    tok, ve = tts.s3gen.tokenizer, tts.ve
    with torch.no_grad():
        quiet = (np.random.default_rng(0).standard_normal(4 * SR16) * 10 ** (-70 / 20)).astype(np.float32)
        st, sl = tok.forward([quiet])
        torch.save(st[0, :sl[0]].cpu().to(torch.int16), a.out / "silence_tokens.pt")

    q: queue.Queue = queue.Queue(maxsize=a.prefetch)
    it, lock = iter(todo), threading.Lock()
    dl = a.out / "dl"

    def downloader():
        while True:
            with lock: s = next(it, None)
            if s is None: q.put(None); return
            for i in range(5):
                try:
                    p = hf_hub_download(REPO, f"parquet/train-{s:05d}-of-00500.parquet", repo_type="dataset", local_dir=str(dl))
                    q.put((s, p)); break
                except Exception as e:
                    if i == 4: log(f"  shard {s} failed: {e!r}"[:200]); q.put((s, None))
                    else: time.sleep(10 * 2 ** i)
    for _ in range(a.prefetch): threading.Thread(target=downloader, daemon=True).start()

    stats_f = (a.out / "utterances.jsonl").open("a", encoding="utf-8")
    pool = ProcessPoolExecutor(a.workers)
    finished, n_shards, n_utt, hours, t0 = 0, 0, 0, 0.0, time.time()
    calib = []
    def prepare(s, p):
        """Read a shard and hand its kept utterances to the CPU pool (returns at once)."""
        try:
            t = pq.read_table(p, columns=["audio", "transcript", "speaker_id", "episode_id", "language"]).to_pylist()
        finally:
            try: os.remove(p)
            except OSError: pass
        base = shard_base(s)
        jobs, meta = [], {}
        for j, r in enumerate(t):
            k = keep.get(base + j)
            if not k: continue
            if Path(r["audio"]["path"] or "").name != Path(k["audio"]).name or r["episode_id"] != k["episode"]:
                log(f"  shard {s} row {j}: order mismatch with metadata; skipped"); continue
            uid = f"deepasmr_en/{base + j:06d}"
            meta[uid] = {"idx": base + j, "speaker": r["speaker_id"], "episode": r["episode_id"], "lang": "en",
                         "text": r["transcript"], "src_path": k["audio"].split("asmr_dataset_leying/")[-1]}
            jobs.append((uid, r["audio"]["bytes"], a.edge_cap_s))
        return s, meta, [pool.submit(work, j) for j in jobs], time.time()

    def finish(s, meta, futs, t_sub):
        nonlocal n_shards, n_utt, hours
        res = [f.result() for f in futs]
        t_cpu = time.time() - t_sub; t_gpu = time.time()
        res = [x for x in res if x[3] and a.min_s <= x[3]["dur"] <= a.max_s]
        if a.calibrate and len(calib) < a.calibrate:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from voicing import measure as pyin_measure
            for uid, x16, _, m, _ in res[: max(0, min(30, a.calibrate - len(calib)))]:
                calib.append({"uid": uid, "fast": m["voiced_frac"], "pyin": pyin_measure(x16, SR16)["voiced_frac"],
                              "episode": meta[uid]["episode"]})
        # GPU: tokens in length-sorted batches
        order = sorted(range(len(res)), key=lambda i: len(res[i][1]))
        toks, embs = [None] * len(res), [None] * len(res)
        with torch.no_grad():
            for b in range(0, len(order), 32):
                ix = order[b:b + 32]
                st, sl = tok.forward([res[i][1] for i in ix])
                for n, i in enumerate(ix): toks[i] = st[n, :sl[n]].cpu().to(torch.int16)
        # speaker embeddings: one per run of <= 8 consecutive utterances of an episode (<= 30 s); the voice encoder
        # computes its mels with librosa on the CPU, and one embedding per utterance cost more than the tokens
        groups, cur = [], []
        for i in sorted(range(len(res)), key=lambda i: (meta[res[i][0]]["episode"], meta[res[i][0]]["idx"])):
            if cur and (meta[res[cur[0]][0]]["episode"] != meta[res[i][0]]["episode"] or len(cur) >= 8
                        or sum(len(res[k][1]) for k in cur + [i]) > 30 * SR16):
                groups.append(cur); cur = []
            cur.append(i)
        if cur: groups.append(cur)
        e = np.asarray(ve.embeds_from_wavs([np.concatenate([res[k][1] for k in g]) for g in groups], sample_rate=SR16)) if groups else []
        for g, v in zip(groups, e):
            for k in g: embs[k] = torch.from_numpy(v).half()
        t_gpu = time.time() - t_gpu
        name = f"en-{s:05d}"
        rows = []
        with tarfile.open(a.out / "audio" / f"{name}.tar", "w") as tf:
            for (uid, x16, ogg, m, _), st_, em in zip(res, toks, embs):
                fn = uid.split("/")[1] + ".opus"
                ti = tarfile.TarInfo(fn); ti.size = len(ogg); ti.mtime = 0
                tf.addfile(ti, io.BytesIO(ogg))
                r = {"uid": uid, **meta[uid], **m, "tokens": int(len(st_)), "path": f"speech/en/audio/{name}.tar#{fn}"}
                stats_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                rows.append({"uid": uid, "speech": st_, "spk": em})
                hours += m["dur"] / 3600
        torch.save(rows, a.out / "tok" / f"{name}.pt")
        stats_f.flush()
        with open(a.out / "done_shards.txt", "a") as fh: fh.write(f"{s}\n")
        n_shards += 1; n_utt += len(res)
        el = time.time() - t0
        log(f"shard {s}: {len(res)} utterances | total {n_shards}/{len(todo)} shards, {n_utt} utt, {hours:.1f} h | "
            f"cpu {t_cpu:.0f} s gpu {t_gpu:.0f} s | {el / n_shards:.0f} s/shard, ETA {(len(todo) - n_shards) * el / n_shards / 60:.0f} min")
        if calib and len(calib) >= a.calibrate and not (a.out / "calibration.jsonl").exists():
            (a.out / "calibration.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calib))
            log(f"calibration written ({len(calib)})")

    prev = None                                   # one shard of lookahead: its CPU work runs during this one's GPU work
    while finished < a.prefetch:
        try: item = q.get(timeout=600)
        except queue.Empty:
            # hf_transfer can hang on a download with no timeout (2026-11-01: three shards stalled for 25 min); exit
            # so the wrapper loop restarts and resumes (done shards are skipped)
            if prev: finish(*prev)
            log("no shard for 10 min: download stalled; exiting for a restart"); os._exit(3)
        if item is None: finished += 1; continue
        if item[1] is None: continue
        cur = prepare(*item)
        if prev: finish(*prev)
        prev = cur
    if prev: finish(*prev)
    pool.shutdown()
    log(f"INGEST_DONE {n_utt} utterances, {hours:.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
