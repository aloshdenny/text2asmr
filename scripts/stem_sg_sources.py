#!/usr/bin/env python3
"""Stems phase 2: mine aoxo/t2a-mommy and aoxo/t2a-daddy (creators' audio, cleared for training) for mouth and adult sounds.

These are voiced roleplays, so a stem can only come from the gaps in the speech. Each recording's word-level transcript
(<file>.m4a.json: word / silence items with times) gives the gaps of at least --min-gap s between words; the interior of
each gap (0.5 s trimmed at both ends) becomes a source row with leaf "*". The leaf is decided afterwards by Gemini
(stem_gemini_check.py: the main sound must be a mouth, sex or mic leaf, with no voice and nothing else), and VAD drops
gaps the transcript missed speech in.

Held-out recordings never enter: every non-yt uid in the held-out labels and the gold kit keys is a "<creator>/<file>.m4a"
recording. Files are sampled across creators (--per-creator files each). Window uids are "<creator>/<file>.m4a_<ms>",
the same shape as the people rows, so train_clap_v8.rec_of() maps them back to the recording.

  python stem_sg_sources.py --held held_labels.jsonl --held-keys asmr_gold_1.key.jsonl asmr_gold_2.key.jsonl \\
      --files 800 --per-creator 3 --out sg_sources.jsonl
"""
from __future__ import annotations
import argparse, json, random, re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MINOR = re.compile(r"(teen|high-?school|school-?girl|underage|minor|loli|age-?play|ageplay|little-?girl|little-?boy|child|"
                   r"\bkid|toddler|step-?daughter|step-?son|incest)", re.I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default="aoxo/t2a-mommy,aoxo/t2a-daddy")
    ap.add_argument("--held", type=Path, nargs="*", default=[]); ap.add_argument("--held-keys", type=Path, nargs="*", default=[])
    ap.add_argument("--files", type=int, default=800); ap.add_argument("--per-creator", type=int, default=3)
    ap.add_argument("--min-gap", type=float, default=7.0); ap.add_argument("--max-gaps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import requests
    from huggingface_hub import HfApi, hf_hub_url, get_token
    held = set()
    for f in a.held + a.held_keys:
        for l in open(f, encoding="utf-8"):
            u = json.loads(l)["uid"]
            if not u.startswith("yt:"): held.add(re.sub(r"_\d+$", "", u))
    H = {"Authorization": "Bearer " + get_token(), "Accept-Encoding": "identity"}
    cands = []
    for repo in a.repos.split(","):
        names = {s.rfilename for s in HfApi().dataset_info(repo).siblings}
        for n in names:
            if n.endswith(".m4a") and n + ".json" in names and "/" in n and not n.startswith("labels/"):
                cands.append((repo, n))
    st = Counter()
    by_c = defaultdict(list)
    for repo, n in cands:
        if n in held: st["held"] += 1; continue
        if MINOR.search(n): st["minor_words"] += 1; continue
        by_c[n.split("/")[0]].append((repo, n))
    rng = random.Random(a.seed); pick = []
    creators = sorted(by_c); rng.shuffle(creators)
    for c in creators:
        fs = by_c[c][:]; rng.shuffle(fs); pick += fs[:a.per_creator]
        if len(pick) >= a.files: break
    pick = pick[:a.files]
    print(f"{len(cands)} files with transcripts, {len(by_c)} creators; picked {len(pick)}", dict(st), flush=True)

    def gaps(repo, n):
        for _ in range(4):
            try:
                r = requests.get(hf_hub_url(repo, n + ".json", repo_type="dataset"), headers=H, timeout=120)
                if r.status_code == 200: break
            except Exception: pass
        else: return repo, n, []
        try: items = r.json()
        except Exception: return repo, n, []
        words = sorted((float(w["start"]), float(w["end"])) for w in items if w.get("type") == "word" and "start" in w)
        out, prev = [], 0.0
        for s, e in words + [(None, None)]:
            if s is None: break
            if s - prev >= a.min_gap: out.append((prev + 0.5, s - 0.5))
            prev = max(prev, e)
        rng2 = random.Random(f"{a.seed}:{n}"); rng2.shuffle(out)
        return repo, n, out[:a.max_gaps]
    n_rows = 0
    with open(a.out, "w", encoding="utf-8") as fh, ThreadPoolExecutor(a.threads) as ex:
        for f in as_completed([ex.submit(gaps, r, n) for r, n in pick]):
            repo, n, gs = f.result()
            st["files_with_gaps" if gs else "files_no_gaps"] += 1
            for s, e in gs:
                fh.write(json.dumps({"uid": n, "rec": n, "uid_sep": "_", "hf": f"{repo}::{n}", "leaf": "*", "start_s": round(s, 2),
                                     "end_s": round(e, 2), "licence": "creator, consented", "src": repo.split("/")[1],
                                     "author": n.split("/")[0], "group": n.split("/")[0], "title": n.split("/", 1)[1]}) + "\n")
                n_rows += 1
    print(n_rows, "gap sources", dict(st))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
