"""Shared paths, ontology and JSONL helpers for the T2A text-dataset builders (docs/DATASET_PLAN.md).

Everything here is read-only over the sources: the HF corpora (public, read with token=False), the text staged from
gs://superfloat-t2a-whisper and the research server's blocklists (copied under data/). Builders write only under out/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # dataset/ in the repo; the work folder on the laptop
DATA = Path(os.environ.get("T2A_DATA", ROOT / "data"))
OUT = Path(os.environ.get("T2A_OUT", ROOT / "out"))


def _project() -> Path:
    """The project's own scripts are reused, not copied: content_filter.py and screen_transcripts.py.
    T2A_PROJECT, else the repo root this package sits in (dataset/t2a_text -> repo), else the laptop copy."""
    for p in (os.environ.get("T2A_PROJECT"), ROOT.parent, r"C:\Users\alosh\t2a_whisper"):
        if p and (Path(p) / "scripts" / "content_filter.py").exists():
            return Path(p)
    raise SystemExit("set T2A_PROJECT to a checkout whose scripts/ has content_filter.py")


PROJECT = _project()
for p in (PROJECT / "scripts", PROJECT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SCHEMA_VERSION = "t2a-text-1"
TAG_VERSION = 1


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16)


def split_of(group: str, test_mod: int = 20) -> str:
    """Held-out split by creator / speaker / channel, never by clip: ~5% of groups go to test, ~5% to dev."""
    h = stable_hash(group) % test_mod
    return "test_heldout" if h == 0 else "dev" if h == 1 else "train"


@lru_cache(maxsize=1)
def ontology() -> dict:
    d = json.load(open(DATA / "ontology" / "ontology_v2.json", encoding="utf-8"))
    leaves = {n["id"]: n for n in d["nodes"] if not n.get("group")}
    return {"version": d["version"], "leaves": leaves, "legacy": d["legacy_labels"]}


def leaf_legacy(leaf: str) -> str | None:
    n = ontology()["leaves"].get(leaf)
    return n.get("legacy_label") if n else None


def leaf_nsfw(leaf: str) -> bool:
    n = ontology()["leaves"].get(leaf)
    return bool(n and n.get("nsfw_hint"))
