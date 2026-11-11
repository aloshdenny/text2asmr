#!/usr/bin/env python3
"""Vocal-event tags for the gaps inside the whispered YouTube videos (transcribe_yt_whisper.py), so their training
windows carry [breathing] / [oral sounds] / [moaning] where the creator breathed or made mouth sounds, as the creator
recordings' windows do (there they came from Qwen3-Omni, later fused with Gemini). Every phrase gap of 0.7-6 s
(the ones build_speech_windows_v2.windows_for turns into a tag) is cut exactly and judged by gemini_vocal_judge's
prompt and model. A gap judged whispering / normal speech means Whisper missed words there: the window builder
drops windows over it.

Writes <work>/gap_labels.jsonl ({"uid": "<id>.m4a_<gap start ms>", "label", "raw", "cost", "dur"}); resumable.
Spend goes on <work>/gemini_ledger.json against --cap (USD, cumulative).

  python tag_yt_whisper_gaps.py --work ~/t2a_local/whisper --cap 5 --limit 40      # pilot: cost per gap
"""
from __future__ import annotations
import argparse, json, os, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gemini_clean_yt import Ledger
from gemini_vocal_judge import PROMPT, cut, judge, parse

# Gemini API direct (the OpenRouter keys stopped working 2026-11-11). gemini-3.1-pro-preview list price, USD per token:
# input (audio included) $2/M, output + thinking $12/M -- an estimate from usageMetadata, not a billed figure.
PRICE_IN, PRICE_OUT = 2e-6, 12e-6


def judge_direct(wav: Path, key: str, model: str) -> dict:
    import base64, urllib.request
    body = {"contents": [{"parts": [{"text": PROMPT}, {"inline_data": {"mime_type": "audio/wav",
                                                                      "data": base64.b64encode(wav.read_bytes()).decode()}}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 2000}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    for i in range(7):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=240).read())
            u = d.get("usageMetadata") or {}
            cost = u.get("promptTokenCount", 0) * PRICE_IN + (u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)) * PRICE_OUT
            txt = "".join(p.get("text", "") for p in ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts", []))
            return {"pred": parse(txt), "raw": txt.strip()[:60], "cost": cost}
        except Exception as e:
            err = getattr(e, "read", lambda: b"")() or str(e).encode()
            if any(x in err for x in (b"429", b"500", b"503", b"504", b"RESOURCE_EXHAUSTED", b"UNAVAILABLE", b"timed out")) and i < 6:
                time.sleep(min(90, 5 * 2 ** i)); continue
            return {"pred": None, "error": err[:160].decode(errors="replace"), "cost": 0.0}
from text2asmr.data.segment import split_alignment


def gaps(align_file: Path, min_gap: float, max_gap: float) -> list[tuple[float, float]]:
    sp = [s for s in split_alignment(json.loads(align_file.read_text()), align_file.stem + ".m4a") if s.kind == "speech"]
    return [(p.end, q.start) for p, q in zip(sp, sp[1:]) if min_gap <= q.start - p.end <= max_gap]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--cap", type=float, required=True, help="USD, cumulative across runs (ledger)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many new gaps (pilot)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--min-gap", type=float, default=0.7)
    ap.add_argument("--max-gap", type=float, default=6.0)
    ap.add_argument("--follow", action="store_true", help="keep polling align/ for new transcripts")
    ap.add_argument("--api", choices=["gemini", "openrouter"], default="gemini")
    ap.add_argument("--model", default="gemini-3.1-pro-preview", help="--api gemini model id (the calibrated judge)")
    a = ap.parse_args()
    key = os.environ["GEMINI_API_KEY" if a.api == "gemini" else "OPENROUTER_API_KEY"]
    out = a.work / "gap_labels.jsonl"
    done = {json.loads(l)["uid"] for l in out.open()} if out.exists() else set()
    ledger = Ledger(a.work / "gemini_ledger.json", a.cap)
    lock, n, tmp = threading.Lock(), [0], Path(tempfile.mkdtemp(prefix="gaps_"))
    pool = ThreadPoolExecutor(a.concurrency)

    def one(src: Path, g0: float, g1: float, uid: str):
        if ledger.over(): return
        wav = tmp / f"{uid}.wav"
        if not cut(str(src), g0, g1 - g0, wav): return
        j = judge_direct(wav, key, a.model) if a.api == "gemini" else judge(wav, key)
        wav.unlink(missing_ok=True)
        ledger.add(j["cost"])
        if j.get("pred") is None and j.get("error"): print(f"  err {uid}: {j['error']}", flush=True); return
        with lock:
            with out.open("a") as f:
                f.write(json.dumps({"uid": uid, "label": j["pred"], "raw": j.get("raw"), "cost": j["cost"], "dur": round(g1 - g0, 2)}) + "\n")
            n[0] += 1
            if n[0] % 200 == 0: print(f"[{time.strftime('%T')}] {n[0]} gaps, ${ledger.spent:.2f}", flush=True)

    while True:
        jobs = []
        for f in sorted((a.work / "align").glob("*.json")):
            src = a.work / "audio" / f"{f.stem}.m4a"
            if not src.exists(): continue
            for g0, g1 in gaps(f, a.min_gap, a.max_gap):
                uid = f"{f.stem}.m4a_{round(g0 * 1000)}"
                if uid not in done: jobs.append((src, g0, g1, uid)); done.add(uid)
        if a.limit: jobs = jobs[: a.limit]
        list(pool.map(lambda j: one(*j), jobs))
        print(f"[{time.strftime('%T')}] pass done: {n[0]} gaps judged, ledger ${ledger.spent:.2f} / ${a.cap}", flush=True)
        if ledger.over() or a.limit or not a.follow: break
        time.sleep(600)
    print("TAG_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
