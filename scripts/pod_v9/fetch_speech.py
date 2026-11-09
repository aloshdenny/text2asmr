#!/usr/bin/env python3
"""Pod side: if the voice session has put speech/manifest.jsonl on aoxo/t2a-base-ds, take up to --cap train rows per
leaf (and --cap-test test rows), screened by content_filter.blocked_title on any text field, and download them under
<out>/speech/. Writes <out>/speech/manifest.jsonl (the rows taken) or nothing when there is no speech/ yet.
A path "speech/.../x.tar#member" is a member of a per-shard tar: the tar is downloaded, the members taken are extracted to
speech/clips/ (the row's path is rewritten to it) and the tar is deleted. split "eval" is the source's test split.
Clips longer than 10 s are kept; the trainer reads their first 10 s. --per-tar N walks the tars in random order and takes
at most N train rows from each, so a small take (the research server's test + replay slice) downloads few tars."""
import argparse, json, random, sys, tarfile, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/workspace/t2a"); sys.path.insert(0, str(Path(__file__).resolve().parent))
from content_filter import blocked_title
from huggingface_hub import HfApi, hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--cap", type=int, default=1500); ap.add_argument("--cap-test", type=int, default=200)
ap.add_argument("--per-tar", type=int, default=0)
a = ap.parse_args()
R = "aoxo/t2a-base-ds"
files = HfApi().list_repo_files(R, repo_type="dataset")
if "speech/manifest.jsonl" not in files: print("NO_SPEECH"); raise SystemExit(0)
rows = [json.loads(l) for l in open(hf_hub_download(R, "speech/manifest.jsonl", repo_type="dataset"), encoding="utf-8")]
have = set(files); n = Counter()
ok = []
for r in rows:
    txt = " ".join(str(r.get(k, "")) for k in ("text", "transcript", "title", "caption")).replace("/", " ")
    if r.get("path", "").split("#")[0] not in have: n["missing"] += 1; continue
    if r.get("split") == "eval": r["split"] = "test"
    if blocked_title(txt): n["blocked"] += 1; continue
    ok.append(r)
rnd = random.Random(0); rnd.shuffle(ok)
if a.per_tar:
    by = {}
    for r in ok: by.setdefault(r["path"].split("#")[0], []).append(r)
    tars = list(by); rnd.shuffle(tars); ok = [r for t in tars for r in by[t]]
cnt = Counter(); take = []; per = Counter()
for r in ok:
    t = r["path"].split("#")[0]; sp = r.get("split", "train"); cap = a.cap if sp == "train" else a.cap_test
    if a.per_tar and sp == "train" and per[t] >= a.per_tar: continue      # test speakers sit in a few tars: no cap
    ls = r.get("ontology_ids") or []
    if ls and any(cnt[(sp, l)] < cap for l in ls):
        take.append(r); cnt.update((sp, l) for l in ls); per[t] += 1
print(f"speech rows {len(rows)}, usable {len(ok)}, taken {len(take)}, dropped {dict(n)}, per leaf {dict(cnt)}", flush=True)
def get(f):
    for k in range(6):
        try: return hf_hub_download(R, f, repo_type="dataset", local_dir=str(a.out))
        except Exception as e: time.sleep(15 * 2 ** k)
clips = a.out / "speech" / "clips"; clips.mkdir(parents=True, exist_ok=True)
members = {}
for r in take:
    if "#" in r["path"]: t, m = r["path"].split("#", 1); members.setdefault(t, {})[m] = r
def get_tar(t):
    f = get(t)
    if not f: return 0
    got = 0
    with tarfile.open(f) as tf:
        for ti in tf:
            r = members[t].get(ti.name) or members[t].get(Path(ti.name).name)
            if r is None or not ti.isfile(): continue
            dst = clips / f"{Path(t).stem}_{Path(ti.name).name}"
            dst.write_bytes(tf.extractfile(ti).read()); r["path"] = str(dst.relative_to(a.out)); r["_ok"] = 1; got += 1
    Path(f).unlink(); return got
with ThreadPoolExecutor(8) as ex: print("tar members extracted", sum(ex.map(get_tar, list(members))), "from", len(members), "tars", flush=True)
plain = [r for r in take if "#" not in r["path"] and "_ok" not in r]
with ThreadPoolExecutor(16) as ex:
    for r, g in zip(plain, ex.map(get, [r["path"] for r in plain])):
        if g: r["_ok"] = 1
take = [r for r in take if r.pop("_ok", 0)]
with open(a.out / "speech" / "manifest.jsonl", "w", encoding="utf-8") as fh:
    for r in take: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("SPEECH_DONE", len(take), flush=True)
