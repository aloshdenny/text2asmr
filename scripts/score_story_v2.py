#!/usr/bin/env python3
"""Score finished generate_t2a_v1.py renders of one script: word error over the whole piece (faster-whisper medium.en
against the script with its tags removed), how many chunks the planner cut it into, the raw chunks' floor under the
voice (before gating), the finished file's floor, and voice similarity to the reference.

  python score_story_v2.py --script story.txt --ref ref.wav --render v1=D:/.../story_x.wav v2=D:/.../story_x.wav
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_decoder_v2 import frame_db, wer

ap = argparse.ArgumentParser()
ap.add_argument("--script", type=Path, required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--render", nargs="+", required=True, help="name=wav (its .takes dir must sit beside it)")
a = ap.parse_args()
import librosa
from faster_whisper import WhisperModel
from chatterbox.models.voice_encoder import VoiceEncoder
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

asr = WhisperModel("medium.en", device="cuda", compute_type="float16")
ve = VoiceEncoder(); ve.load_state_dict(load_file(hf_hub_download("ResembleAI/chatterbox", "ve.safetensors"))); ve.eval()
emb = lambda y: np.asarray(ve.embeds_from_wavs([y], sample_rate=16000))[0]
ref_e = emb(librosa.load(a.ref, sr=16000)[0])
text = re.sub(r"\[[^\]]*\]", " ", a.script.read_text())
floor = lambda y, sr: float(np.percentile(frame_db(y, sr), 10) - np.percentile(frame_db(y, sr), 95))
for spec in a.render:
    name, wav = spec.split("=", 1)
    y, sr = sf.read(wav, dtype="float32")
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    hyp = " ".join(s.text for s in asr.transcribe(y16, language="en", beam_size=5, condition_on_previous_text=False)[0])
    chunks = sorted(Path(wav[:-4] + ".takes").glob("chunk*.wav"))
    raw = [floor(*sf.read(c, dtype="float32")) for c in chunks]
    e = emb(y16)
    print(json.dumps({"name": name, "file": Path(wav).name, "seconds": round(len(y) / sr, 1), "chunks": len(chunks),
                      "wer": round(wer(text, hyp), 3), "raw_floor_db": round(float(np.median(raw)), 1) if raw else None,
                      "final_floor_db": round(floor(y, sr), 1),
                      "spk_sim": round(float(e @ ref_e / np.linalg.norm(e) / np.linalg.norm(ref_e)), 3), "hyp": hyp.strip()}), flush=True)
print("SCORE_DONE")
