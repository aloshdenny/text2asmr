#!/usr/bin/env python3
"""Word-level transcripts of download_yt_whisper.py's kept videos, with mlx-whisper (Apple Silicon).

Whispered speech comes out of Whisper unpunctuated and lower-case ("and then the pentagon and then another plane")
unless it is shown how a script reads: a punctuated initial prompt, carried by conditioning on the previous text,
gives "And then the Pentagon, and then another plane crash in Pennsylvania," -- the form the TTS is prompted with.
hallucination_silence_threshold keeps it from inventing words over long trigger stretches, and three fallback
temperatures instead of six keep trigger stretches from being re-decoded over and over (2.4x real time -> faster); looping text is dropped
later (build_yt_whisper_windows.py).

Writes <work>/align/<id>.json: a flat list of {"type": "word", "start", "end", "word"} (text2asmr.data.segment's
alignment form). Follows screened.jsonl while the downloader runs; stops once it has printed DOWNLOAD_DONE and every
kept video is done.

  python transcribe_yt_whisper.py --work ~/t2a_local/whisper
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

PROMPT = "Hi, everyone. Welcome back! Tonight, I thought we could just relax, and I'll whisper you a little story."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes the videos whose crc32 % n == i")
    ap.add_argument("--backend", choices=["mlx", "faster"], default="mlx",
                    help="faster: faster-whisper on CUDA (RunPod), same model and decoding settings")
    ap.add_argument("--fw-model", default="large-v3-turbo", help="faster backend: name or local CTranslate2 model folder")
    ap.add_argument("--compute-type", default="float16", help="faster backend: int8_float16 fits a 4 GB card easily")
    ap.add_argument("--reverse", action="store_true", help="newest first, so two machines sharing align/ rarely collide")
    ap.add_argument("--done-flag", default="DOWNLOAD_DONE", help="stop once download.log has this and nothing is left")
    a = ap.parse_args()
    import zlib
    if a.backend == "mlx":
        import mlx_whisper
        def transcribe(path):
            out = mlx_whisper.transcribe(path, path_or_hf_repo=a.model, language="en", word_timestamps=True,
                                         condition_on_previous_text=True, initial_prompt=PROMPT,
                                         hallucination_silence_threshold=2.0, temperature=(0.0, 0.4, 0.8))
            return [(w["start"], w["end"], w["word"], w.get("probability", 1.0)) for s in out["segments"] for w in s.get("words", [])]
    else:
        import os, sys
        if os.name == "nt":                                  # Windows: cuBLAS/cuDNN come from the nvidia-* wheels
            for d in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"):
                os.add_dll_directory(str(d)); os.environ["PATH"] = f"{d};{os.environ['PATH']}"
        from faster_whisper import WhisperModel
        fw = WhisperModel(a.fw_model, device="cuda", compute_type=a.compute_type)
        def transcribe(path):
            segs, _ = fw.transcribe(path, language="en", word_timestamps=True, condition_on_previous_text=True,
                                    initial_prompt=PROMPT, hallucination_silence_threshold=2.0, temperature=[0.0, 0.4, 0.8],
                                    vad_filter=False)
            return [(w.start, w.end, w.word, w.probability) for s in segs for w in (s.words or [])]
    si, sn = map(int, a.shard.split("/"))
    (a.work / "align").mkdir(exist_ok=True)
    while True:
        kept = [json.loads(l) for l in (a.work / "screened.jsonl").open()] if (a.work / "screened.jsonl").exists() else []
        todo = [r for r in kept if r.get("keep") and zlib.crc32(r["id"].encode()) % sn == si and not (a.work / "align" / f"{r['id']}.json").exists()
                and (a.work / "audio" / f"{r['id']}.m4a").exists()]
        if not todo:
            log = a.work / "download.log"
            if log.exists() and a.done_flag in log.read_text(errors="replace"): break
            time.sleep(60); continue
        if a.reverse: todo.reverse()
        for r in todo:
            if (a.work / "align" / f"{r['id']}.json").exists(): continue          # done meanwhile by the other machine
            t0 = time.time()
            words = [{"type": "word", "start": round(st, 3), "end": round(en, 3), "word": w.strip(), "p": round(p, 3)}
                     for st, en, w, p in transcribe(str(a.work / "audio" / f"{r['id']}.m4a"))]
            tmp = a.work / "align" / f"{r['id']}.json.tmp"; tmp.write_text(json.dumps(words))
            tmp.rename(a.work / "align" / f"{r['id']}.json")
            print(f"{r['id']}: {len(words)} words, {r['min']} min in {(time.time() - t0) / 60:.1f} min | {r['title'][:60]}", flush=True)
    print("TRANSCRIBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
