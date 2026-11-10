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
    a = ap.parse_args()
    import mlx_whisper, zlib
    si, sn = map(int, a.shard.split("/"))
    (a.work / "align").mkdir(exist_ok=True)
    while True:
        kept = [json.loads(l) for l in (a.work / "screened.jsonl").open()] if (a.work / "screened.jsonl").exists() else []
        todo = [r for r in kept if r.get("keep") and zlib.crc32(r["id"].encode()) % sn == si and not (a.work / "align" / f"{r['id']}.json").exists()
                and (a.work / "audio" / f"{r['id']}.m4a").exists()]
        if not todo:
            if "DOWNLOAD_DONE" in (a.work / "download.log").read_text(errors="replace"): break
            time.sleep(60); continue
        for r in todo:
            t0 = time.time()
            out = mlx_whisper.transcribe(str(a.work / "audio" / f"{r['id']}.m4a"), path_or_hf_repo=a.model, language="en",
                                         word_timestamps=True, condition_on_previous_text=True, initial_prompt=PROMPT,
                                         hallucination_silence_threshold=2.0, temperature=(0.0, 0.4, 0.8))
            words = [{"type": "word", "start": round(w["start"], 3), "end": round(w["end"], 3), "word": w["word"].strip(),
                      "p": round(w.get("probability", 1.0), 3)} for s in out["segments"] for w in s.get("words", [])]
            tmp = a.work / "align" / f"{r['id']}.json.tmp"; tmp.write_text(json.dumps(words))
            tmp.rename(a.work / "align" / f"{r['id']}.json")
            print(f"{r['id']}: {len(words)} words, {r['min']} min in {(time.time() - t0) / 60:.1f} min | {r['title'][:60]}", flush=True)
    print("TRANSCRIBE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
