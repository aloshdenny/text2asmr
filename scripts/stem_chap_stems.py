#!/usr/bin/env python3
"""Creator-titled chapter windows (consented channels, ChapterBench videos excluded) -> stems for the StemMixer.

Each 10 s window carries the one physical sound its chapter title names. A voice screen with a trained checkpoint drops
windows where it hears speech or mouth sounds; at most CAP_LABEL windows per label.
  python stem_chap_stems.py <screen checkpoint dir>   (research server; reads D:/t2a/chaptrain/chapter_train.jsonl)"""
import json, sys, random, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_labels import LABELS
from stem_real_stems import screen, VOICE

B = Path("D:/t2a/chaptrain"); OUT = Path("D:/t2a/mixbench/stems_chap.jsonl"); CAP_LABEL, VOICE_MAX = 600, 0.25


def main(ckpt):
    rows = [json.loads(l) for l in open(B / "chapter_train.jsonl", encoding="utf-8")]
    test = {json.loads(l)["video"] for l in open("D:/t2a/chapterbench/chapterbench.jsonl", encoding="utf-8")}
    rows = [r for r in rows if r["video"] not in test and (B / r["path"]).exists()]
    print("windows", len(rows), flush=True)
    P = screen(ckpt, [str(B / r["path"]) for r in rows]); vi = [LABELS.index(c) for c in VOICE]
    keep = [r for r, p in zip(rows, P) if p[vi].max() <= VOICE_MAX]
    print("after voice screen", len(keep), flush=True)
    random.Random(0).shuffle(keep); per, out = collections.Counter(), []
    for r in keep:
        if per[r["label"]] >= CAP_LABEL: continue
        per[r["label"]] += 1
        out.append({"uid": f"yt:{r['video']}:{int(r['start'] * 1000)}", "path": (B / r["path"]).as_posix(), "leaf": r["label"], "legacy": r["label"],
                    "rec": f"yt:{r['video']}", "src": "chapter-train", "licence": "creator permission (user-stated)", "split": "train",
                    "start_ms": 0, "end_ms": 10000, "dur_ms": 10000, "vad_speech_s": 0.0, "chapter": r["chapter"], "channel": r["channel"]})
    OUT.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print("STEMS", len(out), "videos", len({r["rec"] for r in out}), dict(per), flush=True)


if __name__ == "__main__": main(sys.argv[1])
