#!/usr/bin/env python3
"""Decoder A/B for T2A v2: the same T3 speech tokens rendered through Chatterbox's S3Gen flow and through a
fine-tuned one, so every difference in the output is the decoder's.

Per line (lines.jsonl rows {id, voice, whisper, text}; the reference comes from voices.json {male|female: {normal,
whisper}}): --takes T3 draws with the T2A v1 inference settings (generate_t2a_v1.py defaults), each decoded by every
flow under the same noise seed. Raw S3Gen output is measured -- no trimming, gating or denoising, which would hide
what the decoder does:
  * floor_db: p10 of 20 ms frame levels with the take normalised to a -20 dBFS voice p95 (the hiss between words);
    vnr_db: voice p95 over that floor
  * wer: faster-whisper medium.en against the line
  * voiced_frac: share of speech frames pYIN calls voiced (whisper lines should be low)
  * spk_sim: voice-encoder cosine to the reference clip (does the new decoder keep the voice?)
  * lead_db: loudest 20 ms frame before the first heard word, against the voice p95: the reference's last syllable
    carried into the take ("-at" before "He's") shows here; words: faster-whisper word times

  python ab_decoder_v2.py --lines ab4_lines.jsonl --voices refs/voices.json --flow v2=D:/t2a/t2av2/flow/best/flow.safetensors \\
      --out D:/t2a/t2av2/ab_decoder
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from voicing import measure


def frame_db(x, sr, hop=0.02):
    h = int(sr * hop); n = len(x) // h
    return 10 * np.log10((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1) + 1e-12)


def lead_db(y, sr, first_start):
    db = frame_db(y, sr); n = int(max(0.0, first_start - 0.06) / 0.02)
    return round(float(db[:n].max() - np.percentile(db, 95)), 1) if n > 0 else None


def noise_stats(y, sr):
    db = frame_db(y, sr); voice = np.percentile(db, 95)
    return {"floor_db": round(float(np.percentile(db, 10) - voice - 20), 1), "vnr_db": round(float(voice - np.percentile(db, 10)), 1)}


_norm = lambda s: re.findall(r"[a-z']+", s.lower())


def wer(ref, hyp):
    r, h = _norm(re.sub(r"\[[^\]]*\]", " ", ref)), _norm(hyp); d = list(range(len(h) + 1))     # tags are not words
    for i, x in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(h, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[len(h)] / max(1, len(r))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=Path, required=True)
    ap.add_argument("--voices", type=Path, required=True)
    ap.add_argument("--flow", nargs="+", default=[], help="name=flow.safetensors; 'base' (Chatterbox's own) is always included")
    ap.add_argument("--adapter", default="aoxo/text2asmr-t3-v2", help="T3 adapter (HF repo or local dir) for all takes; 'none' = base Chatterbox")
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=520, help="T3 cap (520 = 20.8 s; 1050 for 40 s lines)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import librosa, soundfile as sf
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from chatterbox.tts import punc_norm, drop_invalid_tokens
    from chatterbox.models.t3.modules.cond_enc import T3Cond
    from faster_whisper import WhisperModel
    from generate_t2a_v1 import PROMPT_TOKENS, load
    a.out.mkdir(parents=True, exist_ok=True)
    model = load("cuda", None if a.adapter in ("", "none") else a.adapter)
    flows = {"base": {k: v.clone() for k, v in model.s3gen.flow.state_dict().items()}}
    for spec in a.flow:
        name, path = spec.split("=", 1); flows[name] = load_file(path, device="cuda")
    asr = WhisperModel("medium.en", device="cuda", compute_type="float16")
    voices = json.loads(a.voices.read_text(encoding="utf-8-sig"))
    lines = [json.loads(l) for l in a.lines.read_text().splitlines() if l.strip()]
    hp, sr = model.t3.hp, model.sr
    res = []
    for ln in lines:
        ref = voices[ln["voice"]]["whisper" if ln.get("whisper") else "normal"]
        model.prepare_conditionals(ref, exaggeration=0.35)
        base = model.conds.t3
        cond = T3Cond(speaker_emb=base.speaker_emb, cond_prompt_speech_tokens=base.cond_prompt_speech_tokens[:, -PROMPT_TOKENS:],
                      emotion_adv=0.35 * torch.ones(1, 1, 1)).to(device=model.device)
        tt = model.tokenizer.text_to_tokens(punc_norm(ln["text"])).to(model.device)
        tt = F.pad(F.pad(torch.cat([tt, tt]), (1, 0), value=hp.start_text_token), (0, 1), value=hp.stop_text_token)
        ref_wav, _ = librosa.load(ref, sr=16000)
        ref_emb = np.asarray(model.ve.embeds_from_wavs([ref_wav], sample_rate=16000))[0]
        for k in range(a.takes):
            torch.manual_seed(1000 * k + 7)
            with torch.inference_mode():
                st = model.t3.inference(t3_cond=cond, text_tokens=tt, max_new_tokens=a.max_new_tokens, temperature=0.65, cfg_weight=0.3,
                                        repetition_penalty=1.2, min_p=0.05, top_p=1.0)[0]
                st = drop_invalid_tokens(st); st = st[st < 6561].to(model.device)
            for name, sd in flows.items():
                model.s3gen.flow.load_state_dict(sd)
                torch.manual_seed(4242 + k)
                with torch.inference_mode():
                    wav, _ = model.s3gen.inference(speech_tokens=st, ref_dict=model.conds.gen)
                y = wav.squeeze(0).float().cpu().numpy()
                f = a.out / name / f"{ln['id']}_t{k}.wav"; f.parent.mkdir(parents=True, exist_ok=True); sf.write(f, y, sr)
                segs = list(asr.transcribe(librosa.resample(y, orig_sr=sr, target_sr=16000), language="en", beam_size=5, word_timestamps=True)[0])
                hyp = " ".join(s.text for s in segs); words = [[w.word.strip(), round(w.start, 2), round(w.end, 2)] for s in segs for w in s.words]
                emb = np.asarray(model.ve.embeds_from_wavs([librosa.resample(y, orig_sr=sr, target_sr=16000)], sample_rate=16000))[0]
                r = {"id": ln["id"], "take": k, "flow": name, "whisper_line": bool(ln.get("whisper")), "ref": Path(ref).name,
                     "file": str(f.relative_to(a.out)), "seconds": round(len(y) / sr, 2), **noise_stats(y, sr),
                     "wer": round(wer(ln["text"], hyp), 3), "lead_db": lead_db(y, sr, words[0][1]) if words else None, "words": words, "voiced_frac": measure(y, sr)["voiced_frac"],
                     "spk_sim": round(float(np.dot(emb, ref_emb) / np.linalg.norm(emb) / np.linalg.norm(ref_emb)), 3), "hyp": hyp.strip()}
                res.append(r); print(json.dumps(r), flush=True)
    (a.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    print("\nflow      floor_db  vnr_db   WER   voiced(whisper lines / spoken lines)  spk_sim")
    for name in flows:
        rs = [r for r in res if r["flow"] == name]
        w = [r["voiced_frac"] for r in rs if r["whisper_line"]]; s = [r["voiced_frac"] for r in rs if not r["whisper_line"]]
        print(f"{name:8s} {np.median([r['floor_db'] for r in rs]):8.1f} {np.median([r['vnr_db'] for r in rs]):7.1f} "
              f"{np.mean([r['wer'] for r in rs]):6.3f}   {np.mean(w) if w else float('nan'):.2f} / {np.mean(s) if s else float('nan'):.2f}"
              f"                     {np.mean([r['spk_sim'] for r in rs]):.3f}")
    print("AB_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
