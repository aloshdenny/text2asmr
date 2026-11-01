#!/usr/bin/env python3
"""Upload the DeepASMR speech part of aoxo/t2a-base-ds (under speech/ only; the README belongs to the sound-event side).

Layout written (from ingest_deepasmr.py + finalize_deepasmr.py outputs):
  speech/manifest.jsonl          one row per window: {path, source, speaker, lang, text, ontology_ids, legacy_labels,
                                 licence, uid, episode, src_path, dur, voiced_frac, voice_db, vnr_db, pauses, split}
  speech/en/audio/en-XXXXX.tar   Ogg/Opus windows; manifest path = "<tar>#<member>"
  speech/en/packs.jsonl          the <= 20 s T3 packs (member uids, tagged text)
  speech/en/t3/shard_*.pt        T3 training rows (S3 tokens, prompt, speaker embedding, tagged text)
  speech/summary.json            counts, content-screen totals per rule, delivery method and its agreement with titles
  speech/screen_episodes.jsonl   per episode: utterances, kept, minor-coded hit count, sexual terms, removed per rule
  speech/README_speech.md        the section to merge into the repo README

The repo is created private when missing; an existing repo that is not private stops the upload (CC BY-NC data).

  python upload_v9_speech.py --final /workspace/v9/final --ingest /workspace/v9 --readme README_speech.md
"""
import argparse, shutil
from pathlib import Path

REPO = "aoxo/t2a-base-ds"

ap = argparse.ArgumentParser()
ap.add_argument("--final", type=Path, required=True)
ap.add_argument("--ingest", type=Path, required=True)
ap.add_argument("--readme", type=Path, required=True)
ap.add_argument("--stage", type=Path, default=Path("/workspace/v9/stage"))
a = ap.parse_args()
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
if not api.dataset_info(REPO).private: raise SystemExit(f"{REPO} is not private: not uploading CC BY-NC data")
s = a.stage / "speech"; (s / "en").mkdir(parents=True, exist_ok=True)
for src, dst in [(a.final / "manifest.jsonl", s / "manifest.jsonl"), (a.final / "summary.json", s / "summary.json"),
                 (a.final / "packs.jsonl", s / "en" / "packs.jsonl"), (a.readme, s / "README_speech.md"),
                 (a.final / "screen_episodes.jsonl", s / "screen_episodes.jsonl")]:
    shutil.copy(src, dst)
# audio: the ingest may have read a broader screen than the final one, so each tar is rewritten with only the members
# the manifest lists (screened-out audio never leaves the pod)
import json, tarfile
want = {}
for l in open(a.final / "manifest.jsonl", encoding="utf-8"):
    t, m = json.loads(l)["path"].split("#"); want.setdefault(Path(t).name, set()).add(m)
(s / "en" / "audio").mkdir(exist_ok=True)
n = 0
for name, members in sorted(want.items()):
    with tarfile.open(a.ingest / "audio" / name) as src, tarfile.open(s / "en" / "audio" / name, "w") as dst:
        for ti in src:
            if ti.name in members: dst.addfile(ti, src.extractfile(ti)); n += 1
print(f"{n} audio windows in {len(want)} tars")
dst = s / "en" / "t3"; dst.mkdir(exist_ok=True)   # hard links: no second copy on the pod's disk, and the walker sees files
for f in (a.final / "t3").iterdir():
    if not (dst / f.name).exists(): (dst / f.name).hardlink_to(f)
api.upload_large_folder(repo_id=REPO, repo_type="dataset", folder_path=str(a.stage), allow_patterns=["speech/**"])
print("UPLOAD_DONE", REPO)
