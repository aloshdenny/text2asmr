#!/usr/bin/env python3
"""Vocal-event tags for the gaps inside the whispered YouTube videos (transcribe_yt_whisper.py), so their training
windows carry [breathing] / [oral sounds] / [moaning] where the creator breathed or made mouth sounds, as the creator
recordings' windows do (there they came from Qwen3-Omni, later fused with Gemini). Every phrase gap of 1.0-6 s
(build_speech_windows_v2.windows_for tags gaps from 0.7 s; shorter ones stay pauses) is cut 0.25 s inside each end and judged by gemini_vocal_judge's
prompt and model. A gap judged whispering / normal speech means Whisper missed words there: the window builder
drops windows over it.

Writes <work>/gap_labels.jsonl ({"uid": "<id>.m4a_<gap start ms>", "label", "raw", "cost", "dur"}); resumable.
Spend goes on <work>/gemini_ledger.json against --cap (USD, cumulative).

  python tag_yt_whisper_gaps.py --work ~/t2a_local/whisper --cap 5 --limit 40      # pilot: cost per gap
"""
from __future__ import annotations
import argparse, json, os, re, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gemini_clean_yt import Ledger
from gemini_vocal_judge import PROMPT, cut, judge, parse

# Gemini API direct (the OpenRouter keys stopped working 2026-11-11). gemini-3.1-pro-preview list price, USD per token:
# input (audio included) $2/M, output + thinking $12/M -- an estimate from usageMetadata, not a billed figure.
PRICE_IN, PRICE_OUT = 2e-6, 12e-6          # Pro list price; Flash costs less, so the ledger over-estimates (cap errs safe)


_TOKEN = {"t": None, "at": 0.0}
_TOKEN_LOCK = threading.Lock()


def vertex_token(config: str) -> str:
    """OAuth token of a gcloud configuration (Vertex AI bills its project's billing account); refreshed every 40 min."""
    import subprocess
    with _TOKEN_LOCK:
        if not _TOKEN["t"] or time.time() - _TOKEN["at"] > 2400:
            _TOKEN["t"] = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, check=True,
                                         env={**os.environ, "CLOUDSDK_ACTIVE_CONFIG_NAME": config}).stdout.strip()
            _TOKEN["at"] = time.time()
        return _TOKEN["t"]


def judge_direct(wav: Path, key: str, model: str, thinking: str = "low", vertex: tuple | None = None,
                 prompt: str = PROMPT, parser=parse) -> dict:
    """Gemini API (key) or, with vertex=(project, gcloud config), Vertex AI's global endpoint: same request body."""
    import base64, urllib.request
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}, {"inline_data": {"mime_type": "audio/wav",
                                                                      "data": base64.b64encode(wav.read_bytes()).decode()}}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 2000,
                                 **({"thinkingConfig": {"thinkingLevel": thinking}} if thinking else {})}}
    url = (f"https://aiplatform.googleapis.com/v1/projects/{vertex[0]}/locations/global/publishers/google/models/{model}:generateContent"
           if vertex else f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}")
    for i in range(7):
        try:
            hdr = {"Content-Type": "application/json", **({"Authorization": f"Bearer {vertex_token(vertex[1])}"} if vertex else {})}
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdr)
            d = json.loads(urllib.request.urlopen(req, timeout=240).read())
            u = d.get("usageMetadata") or {}
            cost = u.get("promptTokenCount", 0) * PRICE_IN + (u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)) * PRICE_OUT
            txt = "".join(p.get("text", "") for p in ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts", []))
            return {"pred": parser(txt), "raw": txt.strip()[:200], "cost": cost}
        except Exception as e:
            err = getattr(e, "read", lambda: b"")() or str(e).encode()
            if any(x in err for x in (b"429", b"500", b"503", b"504", b"RESOURCE_EXHAUSTED", b"UNAVAILABLE", b"timed out")) and i < 6:
                time.sleep(min(90, 5 * 2 ** i)); continue
            return {"pred": None, "error": err[:160].decode(errors="replace"), "cost": 0.0}
from text2asmr.data.segment import split_alignment

# Ontology menu (--menu v2): every leaf of the latest ontology file, read at run time so the tags follow it. The model
# names the main sound, then up to two more it can clearly hear; a sound no leaf fits comes back as "other: <words>",
# kept verbatim so the ontology can grow from what the models hear.
ONTOLOGY = Path(__file__).resolve().parents[1] / "ontology" / "ontology_v2.json"


def load_menu(path: Path = ONTOLOGY) -> tuple[str, dict]:
    d = json.loads(path.read_text())
    leaves = {x["id"]: (x["name"], x.get("legacy_label")) for x in d["nodes"] if not x.get("group") and x["id"] != "other"}
    prompt = ("This is a short clip (1-6 s) from an ASMR recording. Name the sounds in it with these labels: "
              + "; ".join(f"{k} ({n})" for k, (n, _) in leaves.items())
              + ". Answer with the label of the main sound first, then the labels of up to two other sounds you can clearly "
                "hear, comma-separated. If a sound fits none of the labels, write other: followed by a few words describing "
                "it. Labels only, no explanation.")
    return d.get("version", "?"), leaves, prompt


ONT_VERSION, V2_LEAVES, PROMPT_V2 = load_menu() if ONTOLOGY.exists() else ("?", {}, "")


def parse_v2_full(t: str) -> dict:
    """{"main": leaf | "other" | None, "also": [leaves], "other_desc": [free text]} from the model's answer."""
    keys = sorted(V2_LEAVES, key=len, reverse=True); out, desc = [], []
    for part in re.split(r"[,\n;]+", (t or "").lower()):
        part = part.strip(" .*`'\"-")
        if not part: continue
        if part in ("none", "none of these"): out.append("other"); continue
        if part.startswith("other"):
            d = part.split(":", 1)[1].strip() if ":" in part else ""
            out.append("other");  desc += [d] if d else []; continue
        norm = part.replace("-", "_").replace(" ", "_")
        k = next((k for k in keys if norm == k), None) or next((k for k in keys if k in norm), None)
        if k: out.append(k)
    seen = []
    for k in out:
        if k not in seen: seen.append(k)
    return {"main": seen[0] if seen else None, "also": seen[1:3], "other_desc": desc[:3]}


def parse_v2(t: str) -> str | None:
    return parse_v2_full(t)["main"]

ASR_LOCK = threading.Lock()
ASR_PROMPT = "Hi, everyone. Welcome back! Tonight, I thought we could just relax, and I'll whisper you a little story."


def words_inside(src: Path, g0: float, g1: float, trim: float) -> list[str]:
    """Whisper (mlx, turbo) over the gap with 2 s of context each side: the words whose middle falls inside the trimmed
    gap. Gemini calls breathy residue in whisper-ASMR gaps 'whispering' (pilot: 21/27 such gaps held no words), so a
    speech verdict only drops a window when this finds the words Whisper's long-form pass missed."""
    import subprocess, numpy as np, mlx_whisper
    t0 = max(0.0, g0 - 2.0)
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{g1 - t0 + 2.0:.3f}", "-i", str(src),
                                      "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    with ASR_LOCK:
        out = mlx_whisper.transcribe(y, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en",
                                     word_timestamps=True, initial_prompt=ASR_PROMPT)
    return [w["word"].strip() for seg in out["segments"] for w in seg.get("words", [])
            if g0 + trim <= t0 + (w["start"] + w["end"]) / 2 <= g1 - trim]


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
    ap.add_argument("--trim", type=float, default=0.25,
                    help="cut this much off each end of a gap: Whisper starts whispered words late and ends them early, so an "
                         "exact cut holds word tails and Gemini calls it whispering (30/40 in the first pilot)")
    ap.add_argument("--min-judged", type=float, default=0.5, help="gaps shorter than this after trimming are left as pauses")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the inline word check (one Mac GPU, serial: ~20 gaps/min); verify_gap_words.py does it later")
    ap.add_argument("--follow", action="store_true", help="keep polling align/ for new transcripts")
    ap.add_argument("--menu", choices=["legacy", "v2"], default="legacy",
                    help="v2: every leaf of ontology/ontology_v2.json + up to two more sounds + free-text 'other' -> gap_labels_v2.jsonl")
    ap.add_argument("--suffix", default="", help="output / ledger name suffix, e.g. _hydrogen for a second labeller next to the first")
    ap.add_argument("--api", choices=["gemini", "vertex", "openrouter"], default="gemini",
                    help="vertex: Vertex AI on --project via gcloud config --gcloud-config (no 10k/day cap; GCP billing/credits)")
    ap.add_argument("--project", help="--api vertex: Google Cloud project id")
    ap.add_argument("--gcloud-config", default="superfloat", help="--api vertex: gcloud configuration holding the account")
    ap.add_argument("--model", default="gemini-3-flash-preview", help="--api gemini model id: 3.1 Pro is capped at 250 requests/day on this project; Flash high ties medium on human labels (0.73 vs 0.74) without its moaning over-calls")
    ap.add_argument("--thinking", default="high", help="Gemini 3 thinkingLevel ('' = model default: ~1,800 thinking tokens, 4x the cost)")
    ap.add_argument("--key-env", default="GOOGLE_API_KEY", help="env var with the Gemini API key (GEMINI_API_KEY has no Pro quota)")
    a = ap.parse_args()
    key = "" if a.api == "vertex" else os.environ[a.key_env if a.api == "gemini" else "OPENROUTER_API_KEY"]
    vertex = (a.project, a.gcloud_config) if a.api == "vertex" else None
    out = a.work / (("gap_labels_v2" if a.menu == "v2" else "gap_labels") + a.suffix + ".jsonl")
    prompt, parser = (PROMPT_V2, parse_v2) if a.menu == "v2" else (PROMPT, parse)
    done = {json.loads(l)["uid"] for l in out.open()} if out.exists() else set()
    ledger = Ledger(a.work / f"gemini_ledger{a.suffix}.json", a.cap)
    lock, n, tmp = threading.Lock(), [0], Path(tempfile.mkdtemp(prefix="gaps_"))
    pool = ThreadPoolExecutor(a.concurrency)

    def one(src: Path, g0: float, g1: float, uid: str):
        if ledger.over(): return
        wav = tmp / f"{uid}.wav"
        if not cut(str(src), g0 + a.trim, g1 - g0 - 2 * a.trim, wav): return
        j = judge_direct(wav, key, a.model, a.thinking, vertex, prompt, parser) if a.api in ("gemini", "vertex") else judge(wav, key)
        wav.unlink(missing_ok=True)
        ledger.add(j["cost"])
        if j.get("pred") is None and j.get("error"): print(f"  err {uid}: {j['error']}", flush=True); return
        row = {"uid": uid, "label": j["pred"], "raw": j.get("raw"), "cost": j["cost"], "dur": round(g1 - g0, 2)}
        if a.menu == "v2":
            f = parse_v2_full(j.get("raw") or "")
            row.update(also=f["also"], other_desc=f["other_desc"], ontology=ONT_VERSION,
                       legacy=V2_LEAVES[j["pred"]][1] if j["pred"] in V2_LEAVES else "something else")
        if j["pred"] in ("whispering", "normal speech", "soft_speech", "normal_speech", "singing_soft") and not a.no_verify: row["inside"] = words_inside(src, g0, g1, a.trim)
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n[0] += 1
            if n[0] % 200 == 0: print(f"[{time.strftime('%T')}] {n[0]} gaps, ${ledger.spent:.2f}", flush=True)

    while True:
        jobs = []
        for f in sorted((a.work / "align").glob("*.json")):
            src = a.work / "audio" / f"{f.stem}.m4a"
            if not src.exists(): continue
            for g0, g1 in gaps(f, max(a.min_gap, a.min_judged + 2 * a.trim), a.max_gap):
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
