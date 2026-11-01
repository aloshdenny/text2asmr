#!/usr/bin/env python3
"""Pod side: if the voice session has put speech/manifest.jsonl on aoxo/t2a-base-ds, take up to --cap train rows per
leaf (and --cap-test test rows), screened by content_filter.blocked_title on any text field, and download them under
<out>/speech/. Writes <out>/speech/manifest.jsonl (the rows taken) or nothing when there is no speech/ yet."""
import argparse, json, random, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/workspace/t2a")
from content_filter import blocked_title
from huggingface_hub import HfApi, hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--cap", type=int, default=1500); ap.add_argument("--cap-test", type=int, default=200)
a = ap.parse_args()
R = "aoxo/t2a-base-ds"
files = HfApi().list_repo_files(R, repo_type="dataset")
if "speech/manifest.jsonl" not in files: print("NO_SPEECH"); raise SystemExit(0)
rows = [json.loads(l) for l in open(hf_hub_download(R, "speech/manifest.jsonl", repo_type="dataset"), encoding="utf-8")]
have = set(files); n = Counter()
ok = []
for r in rows:
    txt = " ".join(str(r.get(k, "")) for k in ("text", "transcript", "title", "caption")).replace("/", " ")
    if r.get("path") not in have: n["missing"] += 1; continue
    if blocked_title(txt): n["blocked"] += 1; continue
    ok.append(r)
random.Random(0).shuffle(ok); cnt = Counter(); take = []
for r in ok:
    sp = r.get("split", "train"); cap = a.cap if sp == "train" else a.cap_test
    ls = r.get("ontology_ids") or []
    if ls and any(cnt[(sp, l)] < cap for l in ls):
        take.append(r); cnt.update((sp, l) for l in ls)
print(f"speech rows {len(rows)}, usable {len(ok)}, taken {len(take)}, dropped {dict(n)}, per leaf {dict(cnt)}", flush=True)
def get(r):
    for k in range(6):
        try: return hf_hub_download(R, r["path"], repo_type="dataset", local_dir=str(a.out))
        except Exception as e: time.sleep(15 * 2 ** k)
with ThreadPoolExecutor(16) as ex: got = list(ex.map(get, take))
take = [r for r, g in zip(take, got) if g]
(a.out / "speech").mkdir(parents=True, exist_ok=True)
with open(a.out / "speech" / "manifest.jsonl", "w", encoding="utf-8") as fh:
    for r in take: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("SPEECH_DONE", len(take), flush=True)
