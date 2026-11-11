#!/usr/bin/env python3
"""T2A v2 data: content-filtered, denoised speech windows -> S3 tokens (T3) and mels (S3Gen flow).

What changes against prep_t3_v2.py (T2A v1's data):
  * content filter first: a window is dropped when its recording's title names a blocked theme
    (content_filter.blocked_title, fixed 2026-10-18), when the transcript screen blocked its recording, when its own
    script names one (screen_transcripts TERMS / AGES), or when it is on an --exclude uid list
  * every window's voice-to-noise ratio (VNR: speech p95 level over the local p10 floor, 20 ms frames) is scored on
    the raw audio and again after DeepFilterNet3; windows that stay noisy, or whose voice the enhancer ate (whispers
    are at risk), are dropped. Stats are kept for every window so training can also drop noisy creators
  * everything is tokenised from the cleaned audio
  * T3 rows ("span") are runs of consecutive clean windows stitched across quiet gaps (<= --max-gap-s, nothing
    above voice - 30 dB in it) up to a target drawn from [--min-s, --max-span-s], with the gap's pause tag in the
    text, so long stories train on long continuous targets. The 4 s before the span is the continuation prompt
  * S3Gen flow rows ("win"): per window, the cleaned 24 kHz mel (80 x 2 frames per token), its tokens and the
    CAMPPlus x-vector, until --mel-hours of them are stored

Streams recording by recording (download -> decode -> clean -> tokenise -> delete), resumable via done_recordings.txt.

  python clean_speech_v2.py --manifest <speech_windows_v2.jsonl> --out D:/t2a/t2av2/data --hours 300
  python clean_speech_v2.py --manifest ... --out D:/t2a/t2av2/refs --creators DeclanChance,soundkitten --keep-audio

Whisper data (2026-11-10), on the Mac from local YouTube audio (build_yt_whisper_windows.py's manifest, repo "local"):
  python clean_speech_v2.py --manifest ~/t2a_local/whisper/windows.jsonl --local-audio ~/t2a_local/whisper/audio \
      --out ~/t2a_local/whisper/data --device cpu --vram-gb 0 --pause-edges --spans-only --max-voiced 0.2 --hours 200
"""
from __future__ import annotations
import argparse, json, os, queue, random, re, subprocess, sys, threading, time, zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from content_filter import BLOCK, blocked_title
from screen_transcripts import AGES, PARENT_INCEST, TERMS
from whisper_voicing import voiced_share

SR48, SR24, SR16 = 48_000, 24_000, 16_000
TOK16, TOK24 = 640, 960                     # samples per S3 token (40 ms) at 16 / 24 kHz
HOLD_OUT = ("DeclanChance", "soundkitten")  # the A/B voices: kept out of training so the test measures generalisation


def log(m): print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def rec_of(uid: str) -> str: return re.sub(r"_\d+$", "", uid)


def is_eval_creator(c: str, pct: float = 2.0) -> bool:      # same split as train_t3_v2.py
    return zlib.crc32((c or "").encode()) % 10000 < pct * 100


def frame_db(x: np.ndarray, sr: int = SR16, hop: float = 0.02) -> np.ndarray:
    h = int(sr * hop); n = len(x) // h
    if n == 0: return np.full(1, -120.0)
    return 10 * np.log10((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)


def level_stats(x16: np.ndarray, s: float, e: float, ctx: float = 2.0) -> tuple[float, float]:
    """(voice dB, floor dB): p95 of the window's 20 ms frames, p10 of the frames in the window +- ctx s."""
    a, b = int(s * SR16), int(e * SR16)
    voice = float(np.percentile(frame_db(x16[a:b]), 95))
    floor = float(np.percentile(frame_db(x16[max(0, a - int(ctx * SR16)): b + int(ctx * SR16)]), 10))
    return voice, floor


def gap_quiet(x16: np.ndarray, g0: float, g1: float, voice_db: float, margin: float = 25.0, edge: float = 0.25) -> bool:
    """The gap is a pause, not untranscribed speech: 80% of its interior (aligner edges are loose, so `edge` s at each
    end are skipped) sits `margin` dB under the voice. (Requiring every frame to, at 30 dB, stitched almost nothing.)"""
    if g1 - g0 <= 2 * edge + 0.1: return True
    return float(np.percentile(frame_db(x16[int((g0 + edge) * SR16): int((g1 - edge) * SR16)]), 80)) <= voice_db - margin


# The current transcript screen (2026-11-01: minor-coded material only; it replaces transcript_screen{,_v2}.jsonl).
TRANSCRIPT_SCREEN = "transcript_screen_v3.jsonl"


class FinalScreen:
    """The content filter again at training time, against whatever lists are current then (they were regenerated three
    times while this data was being built): the recording is on blocked_recordings.txt or blocked by the current
    transcript screen, its title is blocked, or the row's own script matches the title filter's terms or the transcript
    terms. A span row carries only its first window's uid, so the script check runs on the whole span's text: it is the
    same check screen_speech_manifest.py runs on each window, so no blocked window can ride in a span."""

    def __init__(self, fused: Path = Path(r"D:\t2a\fused"), screen: str = TRANSCRIPT_SCREEN):
        self.recs = {l.strip() for l in open(fused / "blocked_recordings.txt", encoding="utf-8") if l.strip()} \
            if (fused / "blocked_recordings.txt").exists() else set()
        self.recs |= {r["rec"] for r in map(json.loads, open(fused / screen, encoding="utf-8")) if r.get("blocked")}
        self.dropped = 0

    def __call__(self, uid: str, text: str) -> bool:
        """True = keep."""
        rec, t = re.sub(r"_\d+(_x\d+)?$", "", uid), (text or "").lower()
        bad = rec in self.recs or blocked_title(rec) or BLOCK.search(t) or TERMS.search(t) or AGES.search(t) or PARENT_INCEST.search(t)
        self.dropped += bool(bad)
        return not bad


def edge(x16: np.ndarray, t: float, voice_db: float, side: str, need: float = 0.3, slack: float = 0.4,
         keep: float = 0.2, margin: float = 25.0) -> float | None:
    """Where a span may begin (side "start", t = first word's aligned start) or end ("end", t = last word's aligned
    end): `keep` s into a real pause of at least `need` s, quiet = 25 dB under the voice. Up to `slack` s of sound
    between the aligned time and the pause belongs to the word (the aligner starts words late and ends them early:
    a word's head, its decay, a released consonant). None = no pause there: the window sits mid-flow, and a span
    that begins or ends on it teaches the model to open on a half-syllable and stop before its last word fades --
    the T2A v1/v2 adapters did both (72% of their windows ended at voice level); base Chatterbox, trained on whole
    utterances, did neither."""
    h = int(0.02 * SR16)
    lo, hi = (t - slack - need - 0.1, t + 0.06) if side == "start" else (t - 0.06, t + slack + need + 0.1)
    a0, b0 = max(0, int(lo * SR16)), min(len(x16), int(hi * SR16))
    n = (b0 - a0) // h
    if n < 5: return None
    db = 10 * np.log10((x16[a0: a0 + n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)
    quiet = db < voice_db - margin
    order = range(n - 1, -1, -1) if side == "start" else range(n)
    sound = run = 0
    for i in order:
        if quiet[i]:
            run += 1
            if run * 0.02 >= need:
                inner = (i + run) * 0.02 if side == "start" else (i - run + 1) * 0.02   # pause edge next to the word
                return a0 / SR16 + (inner - keep if side == "start" else inner + keep)
        else:
            if run: sound += run; run = 0                # a short dip inside the word's sound
            sound += 1
            if sound * 0.02 > slack + 0.06: return None
    return None


def pause_tag(g: float) -> str: return f"[pause {max(0.5, round(g * 2) / 2):.1f}s]"


def init_deepfilter():
    """DeepFilterNet3. Its logger shells out to git for a commit hash, which does not exist on the server."""
    import df.logger, df.utils
    df.utils.get_commit_hash = df.logger.get_commit_hash = lambda: None
    from df.enhance import enhance, init_df
    model, state, _ = init_df(log_level="ERROR", log_file=None)
    return model, state, enhance


def decode48(path: str) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR48), "-"],
                         capture_output=True, check=True, timeout=900).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="aoxo/t2a-speech-v2 manifests/speech_windows_v2.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, nargs="*",
                    default=[p for p in [Path(r"D:\t2a\fused\blocked_speech_uids.txt")] if p.exists()])
    ap.add_argument("--transcript-screen", type=Path, nargs="*",
                    default=[p for p in [Path(r"D:\t2a\fused") / TRANSCRIPT_SCREEN] if p.exists()])
    ap.add_argument("--hours", type=float, default=300.0, help="raw window hours to process, half per corpus")
    ap.add_argument("--creator-cap-h", type=float, default=1.0)
    ap.add_argument("--creators", default="", help="only these creators, no caps (reference picking)")
    ap.add_argument("--keep-audio", action="store_true", help="also write each kept window's cleaned 24 kHz wav")
    ap.add_argument("--min-clean-vnr", type=float, default=35.0)
    ap.add_argument("--max-voice-drop", type=float, default=6.0, help="dB the enhancer may take off the voice's p95")
    ap.add_argument("--atten-lim", type=float, default=30.0,
                    help="DeepFilterNet attenuation limit dB (0 = none). Unlimited, it wiped ~10%% of phrases: whisper WER "
                         "0.17 -> 0.51, spoken 0.11 -> 0.35; at 30 dB 0.19 / 0.11 (denoise_whisper_check.py, 50 phrases)")
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-span-s", type=float, default=40.0)
    ap.add_argument("--max-gap-s", type=float, default=6.0)
    ap.add_argument("--max-words", type=int, default=110)
    ap.add_argument("--mel-hours", type=float, default=60.0, help="stop storing flow mels after this many hours")
    ap.add_argument("--shard-rows", type=int, default=3000)
    ap.add_argument("--pause-edges", action="store_true",
                    help="spans start and end inside a real pause (edge()): no half-syllable openings or clipped endings")
    ap.add_argument("--spans-only", action="store_true", help="skip the per-window flow rows (S3Gen data)")
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--dl-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-audio", type=Path, default=None, help="manifest rows with repo 'local' read <dir>/<source> instead of the Hub")
    ap.add_argument("--device", default="cuda", help="cuda | mps | cpu")
    ap.add_argument("--quiet-db", type=float, default=25.0,
                    help="a pause (span edge, stitched gap) is this far under the voice. A whisper stands only ~20 dB over "
                         "the room (median of 48 YouTube whisper windows), so at 25 no whisper span had an edge: use 12")
    ap.add_argument("--no-clean", action="store_true",
                    help="skip DeepFilterNet (whisper data: even capped at 30 dB it took the full 30 dB off a quiet whisper "
                         "in 56 of 58 windows, 2026-11-10); --min-clean-vnr then applies to the raw audio")
    ap.add_argument("--voiced-file", type=Path, default=None,
                    help="window_voicing.py output: precomputed voiced shares (uid -> voiced); windows missing from it are computed here")
    ap.add_argument("--max-voiced", type=float, default=0.0,
                    help="drop windows whose voiced share (whisper_voicing.py, pyin) is above this; 0 = no check. Whisper data: 0.2")
    ap.add_argument("--tok-batch", type=int, default=16, help="windows per S3 tokenizer call (4 on a 4 GB card)")
    ap.add_argument("--load-cpu", action="store_true",
                    help="load Chatterbox on the CPU and move only s3gen + the voice encoder to --device (a 4 GB card: T3 alone is 2 GB)")
    ap.add_argument("--vram-gb", type=float, default=6.0, help="cap this process's CUDA memory: uncapped, its cache grew to 15 GB")
    a = ap.parse_args()
    dev = a.device
    if a.vram_gb and dev == "cuda": torch.cuda.set_per_process_memory_fraction(a.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    # ---- content filter + selection ----
    drop_uids = {u.strip() for f in a.exclude for u in open(f, encoding="utf-8") if u.strip()}
    blocked_recs = {r["rec"] for f in a.transcript_screen for r in map(json.loads, open(f, encoding="utf-8")) if r.get("blocked")}
    only = set(filter(None, a.creators.split(",")))
    by_rec: dict[tuple, list] = defaultdict(list); why = Counter()
    for l in a.manifest.open(encoding="utf-8"):
        r = json.loads(l); text = (r.get("text") or "").lower()
        if only and r["creator"] not in only: continue
        if not only and r["creator"] in HOLD_OUT: why["held-out A/B creator"] += 1; continue
        if blocked_title(r["source"]): why["blocked title"] += 1; continue
        if r["source"] in blocked_recs: why["transcript screen"] += 1; continue
        if TERMS.search(text) or AGES.search(text) or PARENT_INCEST.search(text): why["script terms"] += 1; continue
        if r["uid"] in drop_uids: why["exclude list"] += 1; continue
        by_rec[(r["repo"], r["source"])].append(r)
    log(f"content filter dropped {dict(why)}; {sum(map(len, by_rec.values()))} windows in {len(by_rec)} recordings remain")
    recs = sorted(by_rec); rng.shuffle(recs)
    if not only:                                    # creator-capped, corpus-balanced sample in random order
        per_repo, per_creator, picked = Counter(), Counter(), []
        repos = sorted({k[0] for k in recs})
        for k in recs:
            h = sum(w["dur"] for w in by_rec[k]) / 3600; c = by_rec[k][0]["creator"]
            if per_repo[k[0]] + h > a.hours / len(repos) or per_creator[c] + h > a.creator_cap_h: continue
            picked.append(k); per_repo[k[0]] += h; per_creator[c] += h
        recs = picked
        log(f"selected {len(recs)} recordings, {dict((r, round(v)) for r, v in per_repo.items())} h, {len(per_creator)} creators")
    pre_voiced = {r["uid"]: r["voiced"] for r in map(json.loads, open(a.voiced_file))} if a.voiced_file and a.voiced_file.exists() else {}
    done_path = a.out / "done_recordings.txt"
    done = set(done_path.read_text(encoding="utf-8").split("\n")) if done_path.exists() else set()
    todo = [k for k in recs if f"{k[0]}|{k[1]}" not in done]
    log(f"{len(todo)} recordings to do")

    # ---- models ----
    from chatterbox.tts import ChatterboxTTS
    from chatterbox.models.s3gen.utils.mel import mel_spectrogram
    if dev != "cuda" or a.load_cpu:                      # chatterbox checkpoints are saved on cuda; map them
        _load = torch.load
        torch.load = lambda *x, **k: _load(*x, **{**k, "map_location": torch.device("cpu")})
    tts = ChatterboxTTS.from_pretrained("cpu" if a.load_cpu else dev)
    del tts.t3
    if a.load_cpu:
        torch.load = _load
        tts.s3gen.to(dev); tts.ve.to(dev); tts.device = dev
    if dev == "cuda": torch.cuda.empty_cache()
    tok, ve, campp = tts.s3gen.tokenizer, tts.ve, tts.s3gen.speaker_encoder
    dfm, dfs, enhance = init_deepfilter() if not a.no_clean else (None, None, None)
    import torchaudio.functional as AF

    def clean48(x48: np.ndarray) -> np.ndarray:
        """DeepFilterNet3 over the audio in 60 s pieces, 1 s crossfades."""
        L, step, ov = len(x48), 60 * SR48, SR48
        out = np.zeros(L, np.float32); wsum = np.zeros(L, np.float32)
        for s in range(0, L, step):
            a0, b0 = max(0, s - ov), min(L, s + step + ov)
            y = enhance(dfm, dfs, torch.from_numpy(x48[a0:b0])[None],
                        atten_lim_db=a.atten_lim or None).squeeze(0).float().cpu().numpy()
            w = np.ones(b0 - a0, np.float32)
            if a0 > 0: w[:ov] = np.linspace(0, 1, ov)
            if b0 < L: w[-ov:] = np.linspace(1, 0, ov)
            out[a0:b0] += y[: b0 - a0] * w; wsum[a0:b0] += w
        return out / np.maximum(wsum, 1e-6)

    def rs(x: np.ndarray, sr: int) -> np.ndarray:
        return AF.resample(torch.from_numpy(x).to("cpu" if a.load_cpu else dev), SR48, sr).cpu().numpy()   # 2 h at 48 kHz is 1.4 GB

    # ---- network + decode ahead of the GPU ----
    q: queue.Queue = queue.Queue(maxsize=a.prefetch)
    it, lock = iter(todo), threading.Lock()
    dl = a.out / "dl"

    def downloader():
        while True:
            with lock: k = next(it, None)
            if k is None: q.put(None); return
            if k[0] == "local":
                try: q.put((k, decode48(str(a.local_audio / k[1]))))
                except Exception as e: log(f"  failed {k[1]}: {type(e).__name__} {str(e)[:100]}"); q.put((k, None))
                continue
            for i in range(4):
                try:
                    p = hf_hub_download(k[0], k[1], repo_type="dataset", local_dir=str(dl))
                    try: x = decode48(p)
                    finally:
                        try: os.remove(p)
                        except OSError: pass
                    q.put((k, x)); break
                except Exception as e:
                    if i == 3: log(f"  failed {k[1]}: {type(e).__name__} {str(e)[:100]}"); q.put((k, None))
                    else: time.sleep(10 * 2 ** i)
    for _ in range(a.dl_workers): threading.Thread(target=downloader, daemon=True).start()

    stats_f = (a.out / "window_stats.jsonl").open("a", encoding="utf-8")
    audio_dir = a.out / "audio"
    if a.keep_audio: audio_dir.mkdir(exist_ok=True)
    rows, pending = [], []
    shard_i = len(list(a.out.glob("shard_*.pt")))
    mel_s = sum(json.loads(l).get("mel_s", 0) for l in open(a.out / "shards.jsonl")) if (a.out / "shards.jsonl").exists() else 0.0
    tot = Counter(); t0 = time.time(); n_done = 0; finished = 0

    def flush(final=False):
        nonlocal rows, shard_i
        if not rows or (len(rows) < a.shard_rows and not final): return
        p = a.out / f"shard_{shard_i:05d}.pt"; torch.save(rows, p)
        with (a.out / "shards.jsonl").open("a") as fh:
            fh.write(json.dumps({"shard": p.name, "rows": len(rows), "mel_s": round(sum(r["dur"] for r in rows if r.get("mel") is not None), 1)}) + "\n")
        with done_path.open("a", encoding="utf-8") as fh: fh.write("".join(k + "\n" for k in pending))
        pending.clear(); rows, shard_i = [], shard_i + 1
        log(f"  wrote {p.name}")

    @torch.no_grad()
    def tokens_of(wavs16: list[np.ndarray]) -> list[torch.Tensor]:
        out = []
        for b in range(0, len(wavs16), a.tok_batch):
            st, sl = tok.forward(wavs16[b:b + a.tok_batch])
            out += [st[i, :sl[i]].cpu() for i in range(len(sl))]
        return out

    while finished < a.dl_workers:
        item = q.get()
        if item is None: finished += 1; continue
        (repo, src), x48 = item
        n_done += 1
        if x48 is None: continue                   # download failed: not marked done, a rerun retries it
        try:
            ws = sorted(by_rec[(repo, src)], key=lambda w: w["start"])
            dur = len(x48) / SR48
            # clean only what the windows (and their prompts) need
            spans = sorted((max(0.0, (w["prompt_start"] if w.get("prompt_start") is not None else w["start"]) - 1.2),
                            min(dur, w["end"] + 2.5)) for w in ws)
            regions = []
            for s, e in spans:
                if regions and s <= regions[-1][1] + 6.5: regions[-1][1] = max(regions[-1][1], e)
                else: regions.append([s, e])
            c48 = x48 if a.no_clean else np.zeros_like(x48)
            for s, e in ([] if a.no_clean else regions):
                c48[int(s * SR48): int(e * SR48)] = clean48(x48[int(s * SR48): int(e * SR48)])
            raw16, c16, c24 = rs(x48, SR16), rs(c48, SR16), rs(c48, SR24)
            del x48, c48
            # ---- per-window noise scores ----
            st = []
            for w in ws:
                rv, rf = level_stats(raw16, w["start"], w["end"]); cv, cf = level_stats(c16, w["start"], w["end"])
                keep = (cv - cf) >= a.min_clean_vnr and (rv - cv) <= a.max_voice_drop and w["end"] <= dur
                vs = None
                if keep and a.max_voiced:                   # whisper data: the window itself must be whispered
                    vs = pre_voiced.get(w["uid"])
                    if vs is None: vs = voiced_share(raw16[int(w["start"] * SR16): int(w["end"] * SR16)], SR16)
                    keep = vs == vs and vs <= a.max_voiced
                    tot["voiced dropped"] += not keep
                st.append({"uid": w["uid"], "creator": w["creator"], "repo": repo, "dur": w["dur"], "raw_vnr": round(rv - rf, 1),
                           "clean_vnr": round(cv - cf, 1), "raw_floor": round(rf, 1), "voice": round(cv, 1),
                           "voice_drop": round(rv - cv, 1), "voiced": None if vs is None else round(vs, 3), "keep": bool(keep)})
                tot["windows"] += 1; tot["kept"] += keep; tot["kept_s"] += w["dur"] * keep; tot["raw_s"] += w["dur"]
            for s in st: stats_f.write(json.dumps(s) + "\n")
            stats_f.flush()
            kept = [(w, s) for w, s in zip(ws, st) if s["keep"]]
            if not kept: pending.append(f"{repo}|{src}"); continue
            # ---- flow rows: one per kept window ----
            seg16, seg24 = [], []
            if a.spans_only: kept_w = []
            else: kept_w = kept
            for w, s in kept_w:
                n = int((w["end"] - w["start"]) * SR16) // TOK16
                a16, a24 = int(w["start"] * SR16), int(w["start"] * SR24)
                seg16.append(c16[a16: a16 + n * TOK16]); seg24.append(c24[a24: a24 + n * TOK24])
            wtok = tokens_of(seg16) if seg16 else []
            with torch.no_grad():                       # one at a time: a padded batch pools the padding into the x-vector
                xv = [campp.inference([torch.from_numpy(x).to(dev)]).squeeze(0).cpu() for x in seg16]
            for i, (w, s) in enumerate(kept_w):
                if a.keep_audio:
                    import soundfile as sf
                    sf.write(audio_dir / f"{w['uid'].replace('/', '__')}.wav", seg24[i], SR24)
                mel = None
                if mel_s < a.mel_hours * 3600:
                    with torch.no_grad():
                        mel = mel_spectrogram(torch.from_numpy(seg24[i]).to(dev)[None]).squeeze(0).cpu()   # (80, 2n)
                    n = min(len(wtok[i]), mel.shape[1] // 2); mel = mel[:, : 2 * n].half(); wtok[i] = wtok[i][:n]
                    mel_s += w["dur"]
                rows.append({"kind": "win", "uid": w["uid"], "creator": w["creator"], "repo": repo, "dur": w["dur"],
                             "text": w["text"], "speech": wtok[i].to(torch.int16), "mel": mel,
                             "xvec": xv[i].half(), "clean_vnr": s["clean_vnr"], "raw_vnr": s["raw_vnr"]})
            # ---- T3 rows: stitched spans of consecutive clean windows ----
            idx = {w["uid"]: j for j, w in enumerate(ws)}
            # where a span may start / end: in a real pause before its first word / after its last (None = mid-flow)
            e0 = {w["uid"]: edge(c16, w["start"], s["voice"], "start", margin=a.quiet_db) for w, s in kept} if a.pause_edges else {}
            e1 = {w["uid"]: edge(c16, w["end"], s["voice"], "end", margin=a.quiet_db) for w, s in kept} if a.pause_edges else {}
            beg = lambda w: e0[w["uid"]] if a.pause_edges else w["start"]
            fin = lambda w: e1[w["uid"]] if a.pause_edges else w["end"]
            chains, cur, target = [], [], 0.0
            for w, s in kept:
                if cur:
                    pw, ps = cur[-1]; g = w["start"] - pw["end"]
                    why_not = ("not adjacent" if idx[w["uid"]] != idx[pw["uid"]] + 1 else "gap too long" if not 0 <= g <= a.max_gap_s
                               else "target reached" if w["end"] - cur[0][0]["start"] > target
                               else "too many words" if sum(len(x["text"].split()) for x, _ in cur) + len(w["text"].split()) > a.max_words
                               else "gap not quiet" if not gap_quiet(c16, pw["end"], w["start"], max(ps["voice"], s["voice"]), margin=a.quiet_db) else "")
                    if why_not in ("target reached", "too many words") and a.pause_edges and (fin(pw) is None or beg(w) is None) \
                            and w["end"] - cur[0][0]["start"] <= a.max_span_s:
                        why_not = ""                    # no pause to break at here: run on to one (within --max-span-s)
                    tot["stitch: " + (why_not or "joined")] += 1
                    if not why_not: cur.append((w, s)); continue
                    chains.append(cur)
                cur, target = [(w, s)], rng.uniform(a.min_s, a.max_span_s)
            if cur: chains.append(cur)
            if a.pause_edges:                           # a span begins and ends in a pause: trim it back to windows that do
                trimmed = []
                for ch in chains:
                    i, j = 0, len(ch)
                    while i < j and beg(ch[i][0]) is None: i += 1
                    while j > i and fin(ch[j - 1][0]) is None: j -= 1
                    tot["edge: windows dropped"] += len(ch) - (j - i)
                    if j > i: trimmed.append(ch[i:j])
                    else: tot["edge: spans lost"] += 1
                chains = trimmed
                if not chains: pending.append(f"{repo}|{src}"); continue      # nothing begins and ends in a pause
            pieces, owners = [], []
            for ci, ch in enumerate(chains):
                for j, (w, _) in enumerate(ch):
                    s_ = beg(w) if j == 0 else w["start"]
                    e = ch[j + 1][0]["start"] if j + 1 < len(ch) else fin(w)
                    n = int((e - s_) * SR16) // TOK16
                    pieces.append(c16[int(s_ * SR16): int(s_ * SR16) + n * TOK16]); owners.append(ci)
            ptok = tokens_of(pieces)
            span_wavs, prompts, prompt_of = [], [], {}
            for ci, ch in enumerate(chains):
                s0, s1 = beg(ch[0][0]), fin(ch[-1][0])
                span_wavs.append(c16[int(s0 * SR16): int(s1 * SR16)])
                if s0 >= 4.0:
                    prompt_of[ci] = len(prompts); prompts.append(c16[int((s0 - 4.0) * SR16): int(s0 * SR16)])
            prtok = tokens_of(prompts) if prompts else []
            with torch.no_grad():
                spk = np.asarray(ve.embeds_from_wavs(span_wavs, sample_rate=SR16))
            for ci, ch in enumerate(chains):
                parts = [ch[0][0]["text"].strip()]
                for (pw, _), (w, _) in zip(ch, ch[1:]):
                    g = w["start"] - pw["end"]
                    if g >= 0.7: parts.append(pause_tag(g))
                    parts.append(w["text"].strip())
                speech = torch.cat([t for t, o in zip(ptok, owners) if o == ci])
                rows.append({"kind": "span", "uid": ch[0][0]["uid"] + f"_x{len(ch)}", "creator": ch[0][0]["creator"], "repo": repo,
                             "dur": round(fin(ch[-1][0]) - beg(ch[0][0]), 3), "pause_edges": a.pause_edges, "n_windows": len(ch), "text": " ".join(parts),
                             "speech": speech.to(torch.int16),
                             "prompt": prtok[prompt_of[ci]].to(torch.int16) if ci in prompt_of else None,
                             "spk": torch.from_numpy(spk[ci]).half(),
                             "clean_vnr": float(np.median([s["clean_vnr"] for _, s in ch]))})
                tot["spans"] += 1; tot["span_s"] += rows[-1]["dur"]
                if a.keep_audio:
                    import soundfile as sf
                    s0, s1 = beg(ch[0][0]), fin(ch[-1][0])
                    sf.write(audio_dir / f"span__{rows[-1]['uid'].replace('/', '__')}.wav", c24[int(s0 * SR24): int(s1 * SR24)], SR24)
            pending.append(f"{repo}|{src}")               # done only once its rows exist
            if dev == "mps": torch.mps.empty_cache()      # MPS keeps every freed buffer: 28 GB after 20 recordings on a 16 GB Mac
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); log(f"  OOM on {src}; skipped")
        except Exception as e:
            log(f"  {src}: {type(e).__name__} {str(e)[:160]}")
            if "CUDA error" in str(e):
                # the CUDA context is gone: every later recording would fail and be lost (2026-11-01 lost ~2,270 so).
                # Keep what is finished and stop; a rerun resumes.
                flush(final=True); log("CUDA context lost: stopping; rerun to resume"); return 1
        flush()
        if n_done % 20 == 0:
            el = time.time() - t0
            log(f"{n_done}/{len(todo)} recordings | windows kept {tot['kept']}/{tot['windows']} "
                f"({tot['kept_s'] / 3600:.1f} of {tot['raw_s'] / 3600:.1f} h) | spans {tot['spans']} ({tot['span_s'] / 3600:.1f} h) | "
                f"mel {mel_s / 3600:.1f} h | {n_done / el * 3600:.0f} rec/h, ETA {(len(todo) - n_done) * el / n_done / 3600:.1f} h | "
                + ", ".join(f"{k[8:]} {v}" for k, v in sorted(tot.items()) if k.startswith("stitch: ")))
    flush(final=True)
    log(f"CLEAN_DONE {dict(tot)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
