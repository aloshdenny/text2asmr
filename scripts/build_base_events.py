#!/usr/bin/env python3
"""aoxo/t2a-base-ds events/: human-labelled AudioSet and FSD50K clips mapped to ontology v2 leaves, capped per leaf.

Run on a pod with ~120 GB of disk (the AudioSet mirror is 58 GB of 24 kbps Opus parquet; files are fetched in
parallel, read twice, then deleted).

  python build_base_events.py --ontology ontology/ontology_v2.json --csv-dir csv/ --out /workspace/base_ds \\
      --cap-train 1500 --cap-test 200

Sources
  AudioSet  danjacobellis/audioset_opus_24kbps (1.9M clips, Ogg Opus 24 kbps mono 48 kHz; labels = positions in
            AudioSet's ontology.json, not class_labels_indices.csv; checked against the official segment CSVs before
            anything is selected). The
            stream is copied, not re-encoded, cut to 10.0 s. Split: the mirror holds almost no eval segments, so
            AudioSet's test rows are a fixed tenth of the selected clips (sha1("audioset:<ytid>") % 10 == 1, see
            heldout_bucket), plus any official eval segment.
  FSD50K    labels and metadata from Fhrozen/FSD50k, audio (original wavs) from the Chand0320/fsd50k_hf parquet
            mirror. FSD50K propagates every label to its ancestors, so a clip keeps only its most
            specific labels before mapping (a "Pour" clip is not also "Liquid" -> water). The 10 s window with the most
            energy is encoded to 48 kbps mono Opus. Split: FSD50K eval is test, dev is train.
A leaf takes a MID's clips only if ontology v2 maps the MID to it (exact MIDs, no descendants).

Filters
  - any clip carrying an exclude_audioset MID (child voices, baby sounds, children's music, lullabies) is dropped;
  - FSD50K clips whose title, tags or description content_filter.blocked_title blocks are dropped (AudioSet has no
    titles: its child labels are the screen).
Caps: leaves are filled rarest first; a clip counts towards every leaf it carries, FSD50K before AudioSet balanced
before AudioSet unbalanced, random within each. Common leaves (speech, music) overshoot their cap through co-labels.
Out: <out>/events/<source>/<hh>/<id>.opus, <out>/events/manifest.jsonl, <out>/events/stats.json
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, random, re, subprocess, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from content_filter import blocked_title

AS_REPO, FSD_PQ = "danjacobellis/audioset_opus_24kbps", "Chand0320/fsd50k_hf"
AS_LICENCE = "AudioSet labels CC BY 4.0 (Google); audio from YouTube, rights with the uploaders (research use)"
FSD_LIC = {"creativecommons.org/publicdomain/zero": "CC0-1.0", "creativecommons.org/licenses/by/": "CC-BY",
           "creativecommons.org/licenses/by-nc/": "CC-BY-NC", "creativecommons.org/licenses/sampling+": "Sampling+"}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def hh(x: str) -> str: return hashlib.sha1(x.encode()).hexdigest()[:2]


def fsd_licence(url: str) -> str:
    for k, v in FSD_LIC.items():
        if k in url: return v
    return url


def load_ontology(p: Path):
    d = json.loads(p.read_text())
    leaves = [n for n in d["nodes"] if not n.get("group")]
    leaf_of = defaultdict(list)
    for n in leaves:
        for m in n["audioset"]: leaf_of[m["mid"]].append(n["id"])
    legacy = {n["id"]: n["legacy_label"] for n in leaves}
    return d, leaf_of, legacy, {x["mid"] for x in d["exclude_audioset"]}


def as_candidates(a, leaf_of, child, idx_mid, official):
    """Pass 1 over the mirror: (file, row, ytid, mids, leaves, split) for every clip with a mapped leaf."""
    from huggingface_hub import HfApi
    import pyarrow.parquet as pq
    files = sorted(f for f in HfApi().list_repo_files(AS_REPO, repo_type="dataset") if f.endswith(".parquet"))
    if a.as_files: files = files[:a.as_files]
    cands, checks, lock = [], Counter(), threading.Lock()
    tot = Counter()

    def one(f):
        lp = fetch(AS_REPO, f, a.work / "as")
        t = pq.read_table(lp, columns=["path", "label"])
        out, ck, n = [], Counter(), Counter()
        for i, (path, labs) in enumerate(zip(t.column("path").to_pylist(), t.column("label").to_pylist())):
            yt = Path(path).stem[1:]
            mids = {idx_mid[j] for j in labs}
            split = "test" if "eval" in path.lower() else "train"
            n[split] += 1
            if yt in official:                       # the mirror's label indices must name the official labels
                ck["match" if mids == official[yt] else "mismatch"] += 1
            if child & mids: n["child"] += 1; continue
            leaves = sorted({l for m in mids for l in leaf_of.get(m, [])})
            if leaves: out.append((lp, i, yt, sorted(mids), leaves, split, "balanced" in path.lower()))
        with lock:
            cands.extend(out); checks.update(ck); tot.update(n)
            log(f"pass1 {f}: {len(out)} mapped, label check {dict(ck)}")
    with ThreadPoolExecutor(a.dl_workers) as ex: list(ex.map(one, files))
    log(f"AudioSet rows {dict(tot)}; label check {dict(checks)}")
    if checks["mismatch"] > 0.02 * max(1, checks["match"]): raise SystemExit("mirror label indices do not match the official CSVs")
    return cands, dict(tot), dict(checks)


def fsd_candidates(a, leaf_of, child, ont_parents):
    rows = []
    info = {}
    for sp in ("dev", "eval"):
        info.update(json.loads((a.csv_dir / f"fsd_{sp}_clips_info_FSD50K.json").read_text()))
    n = Counter()
    for sp in ("dev", "eval"):
        for r in csv.DictReader(open(a.csv_dir / f"fsd_{sp}.csv", encoding="utf-8")):
            mids = set(r["mids"].split(","))
            if child & mids: n["child"] += 1; continue
            meta = info.get(r["fname"], {})
            text = " ".join([meta.get("title", ""), " ".join(meta.get("tags", [])), meta.get("description", "")]).replace("/", " ")
            if blocked_title(text): n["content_filter"] += 1; continue
            spec = {m for m in mids if not any(m in ont_parents(o) for o in mids if o != m)}
            leaves = sorted({l for m in spec for l in leaf_of.get(m, [])})
            if not leaves: continue
            rows.append({"fname": r["fname"], "split": "test" if sp == "eval" else "train", "mids": sorted(spec), "leaves": leaves,
                         "fsd_split": sp, "licence": fsd_licence(meta.get("license", "")), "title": meta.get("title", "")})
    log(f"FSD50K mapped {len(rows)}; dropped {dict(n)}")
    return rows, dict(n)


def heldout_bucket(rows: list[dict]) -> int:
    """AudioSet's held-out rows: the mirror has (almost) no eval segments, so a fixed hash tenth of the selected train
    clips becomes test (CLAP v9's val is the sha1 % 10 == 0 tenth of what stays train)."""
    n = 0
    for r in rows:
        if r["source"] == "audioset" and r["split"] == "train" and int(hashlib.sha1(f"audioset:{r['source_id']}".encode()).hexdigest(), 16) % 10 == 1:
            r["split"] = "test"; n += 1
    return n


def write_out(ev: Path, rows: list[dict], d: dict, extra: dict) -> dict:
    rows.sort(key=lambda r: r["path"])
    with open(ev / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    per = {sp: Counter(l for r in rows if r["split"] == sp for l in r["ontology_ids"]) for sp in ("train", "test")}
    stats = {"clips": len(rows), "by_source_split": Counter(f"{r['source']}/{r['split']}" for r in rows),
             "per_leaf": {n["id"]: {"train": per["train"].get(n["id"], 0), "test": per["test"].get(n["id"], 0)}
                          for n in d["nodes"] if not n.get("group")},
             "per_legacy": {sp: Counter(l for r in rows if r["split"] == sp for l in r["legacy_labels"]) for sp in ("train", "test")},
             "licences": Counter(r["licence"] for r in rows), **extra,
             "hours": round(sum(r["duration"] for r in rows) / 3600, 1)}
    (ev / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def select(pool: list[dict], cap: int, seed: int) -> list[dict]:
    """Fill leaves rarest first; pool is in priority order (tiers), shuffled within a tier."""
    rng = random.Random(seed)
    tiers = defaultdict(list)
    for r in pool: tiers[r["tier"]].append(r)
    by_leaf = defaultdict(list)
    for t in sorted(tiers):
        for r in rng.sample(tiers[t], len(tiers[t])):
            for l in r["leaves"]: by_leaf[l].append(r)
    have, picked, taken = Counter(), [], set()
    for leaf in sorted(by_leaf, key=lambda l: len(by_leaf[l])):
        for r in by_leaf[leaf]:
            if have[leaf] >= cap: break
            if r["key"] in taken: continue
            taken.add(r["key"]); picked.append(r)
            for l in r["leaves"]: have[l] += 1
    return picked


def fetch(repo: str, f: str, local: Path) -> str:
    """hf_hub_download with backoff: thousands of single-file requests run into the Hub's rate limit."""
    from huggingface_hub import hf_hub_download
    for k in range(8):
        try: return hf_hub_download(repo, f, repo_type="dataset", local_dir=str(local))
        except Exception as e:
            if k == 7: raise
            time.sleep(min(300, 15 * 2 ** k)); log(f"retry {f}: {str(e)[:120]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", type=Path, required=True)
    ap.add_argument("--csv-dir", type=Path, required=True,
                    help="{balanced_train,unbalanced_train,eval}_segments.csv, fsd_{dev,eval}.csv, fsd_*_clips_info_FSD50K.json, as_ontology.json")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--work", type=Path, default=Path("/workspace/work"))
    ap.add_argument("--cap-train", type=int, default=1500); ap.add_argument("--cap-test", type=int, default=200)
    ap.add_argument("--dl-workers", type=int, default=8); ap.add_argument("--enc-workers", type=int, default=16)
    ap.add_argument("--as-files", type=int, default=0, help="smoke test: only the first N mirror files")
    ap.add_argument("--fsd-limit", type=int, default=0, help="smoke test: only the first N FSD50K clips per split")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ev = a.out / "events"; ev.mkdir(parents=True, exist_ok=True); a.work.mkdir(parents=True, exist_ok=True)
    d, leaf_of, legacy, child = load_ontology(a.ontology)
    official = {}
    for f in ("balanced_train_segments.csv", "unbalanced_train_segments.csv", "eval_segments.csv"):
        for line in open(a.csv_dir / f, encoding="utf-8"):
            if line.startswith("#"): continue
            yt, _, _, labs = line.split(", ", 3); official[yt] = set(labs.strip().strip('"').split(","))
    eval_ids = {line.split(", ")[0] for line in open(a.csv_dir / "eval_segments.csv", encoding="utf-8") if not line.startswith("#")}
    asont = json.loads((a.csv_dir / "as_ontology.json").read_text())
    idx_mid = {j: n["id"] for j, n in enumerate(asont)}          # the mirror's label j is ontology.json's j-th class
    par = defaultdict(set)
    for n in asont:
        for c in n["child_ids"]: par[c].add(n["id"])
    memo = {}

    def ancestors(m):
        if m not in memo:
            memo[m] = set()
            for p in par[m]: memo[m] |= {p} | ancestors(p)
        return memo[m]

    fsd, fsd_drop = fsd_candidates(a, leaf_of, child, ancestors)
    if a.fsd_limit: fsd = [r for r in fsd if r["split"] == "train"][:a.fsd_limit] + [r for r in fsd if r["split"] == "test"][:a.fsd_limit]
    asc, as_tot, as_check = as_candidates(a, leaf_of, child, idx_mid, official)
    pool = {"train": [], "test": []}
    for r in fsd:
        pool[r["split"]].append({**r, "tier": 0, "key": "fsd50k:" + r["fname"], "source": "fsd50k"})
    for lp, i, yt, mids, leaves, split, bal in asc:
        split = "test" if yt in eval_ids else "train"     # mirror paths do not always say "eval"
        pool[split].append({"tier": 1 if bal else 2, "key": "audioset:" + yt, "source": "audioset", "file": lp, "row": i,
                            "ytid": yt, "mids": mids, "leaves": leaves, "split": split})
    picked = select(pool["train"], a.cap_train, a.seed) + select(pool["test"], a.cap_test, a.seed + 1)
    log(f"selected {len(picked)} clips ({Counter(r['split'] for r in picked)}; {Counter(r['source'] for r in picked)})")

    # pass 2: write audio
    import numpy as np, soundfile as sf
    rows, rows_lock = [], threading.Lock()

    def put(r, rel, dur, licence, sid, labels_named):
        with rows_lock:
            rows.append({"path": rel, "source": r["source"], "source_id": sid, "split": r["split"], "ontology_ids": r["leaves"],
                         "legacy_labels": sorted({legacy[l] for l in r["leaves"]}), "source_mids": r["mids"],
                         "source_labels": labels_named, "licence": licence, "duration": round(dur, 2)})

    name_of = {n["id"]: n["name"] for n in asont}

    import io
    import pyarrow.parquet as pq

    def fsd_one(r, data: bytes):
        rel = f"events/fsd50k/{hh(r['fname'])}/{r['fname']}.opus"; dst = a.out / rel
        try:
            y, s = sf.read(io.BytesIO(data), dtype="float32", always_2d=True); y = y.mean(1)
            win = int(10 * s); st = 0
            if len(y) > win:                       # the 10 s window with the most energy, 0.5 s steps
                e = np.concatenate([[0], np.cumsum(y.astype(np.float64) ** 2)]); hop = s // 2
                starts = np.arange(0, len(y) - win + 1, hop); st = int(starts[np.argmax(e[starts + win] - e[starts])])
            seg = y[st:st + win]
            dst.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(s), "-ac", "1", "-i", "pipe:0", "-ar", "48000",
                                "-c:a", "libopus", "-b:a", "48k", "-ac", "1", str(dst)], input=seg.tobytes(), capture_output=True)
            if p.returncode: raise RuntimeError(p.stderr[-200:])
            put(r, rel, len(seg) / s, r["licence"], r["fname"], [name_of.get(m, m) for m in r["mids"]])
        except Exception as e: log(f"fsd {r['fname']} failed: {e!r}")

    # FSD50K audio from a parquet mirror of the original wavs (id = FSD50K fname): 50 shards instead of ~10k single-file
    # requests, which run into the Hub's rate limit
    want = {r["fname"]: r for r in picked if r["source"] == "fsd50k"}
    from huggingface_hub import HfApi
    shards = sorted(f for f in HfApi().list_repo_files(FSD_PQ, repo_type="dataset") if f.endswith(".parquet"))

    def fsd_shard(f):
        lp = fetch(FSD_PQ, f, a.work / "fsdpq"); pf = pq.ParquetFile(lp); off = 0; n = 0
        for g in range(pf.metadata.num_row_groups):
            ids = [str(x) for x in pf.read_row_group(g, columns=["id"]).column("id").to_pylist()]
            hit = [k for k, x in enumerate(ids) if x in want]
            if hit:
                col = pf.read_row_group(g, columns=["audio"]).column("audio")
                for k in hit: fsd_one(want[ids[k]], col[k].as_py()["bytes"]); n += 1
            off += len(ids)
        os.remove(lp); log(f"fsd shard {f}: {n}")
    with ThreadPoolExecutor(a.dl_workers) as ex: list(ex.map(fsd_shard, shards))
    log(f"FSD50K written: {sum(r['source'] == 'fsd50k' for r in rows)} of {len(want)}")

    by_file = defaultdict(list)
    for r in picked:
        if r["source"] == "audioset": by_file[r["file"]].append(r)

    def as_file(item):
        lp, rs = item
        pf = pq.ParquetFile(lp); rg_rows = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
        need = defaultdict(list)
        for r in rs: need[int(np.searchsorted(rg_rows, r["row"], side="right") - 1)].append(r)
        for g, grs in need.items():
            col = pf.read_row_group(g, columns=["opus"]).column("opus")
            for r in grs:
                b = col[r["row"] - int(rg_rows[g])].as_py()["bytes"]
                rel = f"events/audioset/{hh(r['ytid'])}/{r['ytid']}.opus"; dst = a.out / rel; dst.parent.mkdir(parents=True, exist_ok=True)
                p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-t", "10", "-c:a", "copy", "-f", "ogg", str(dst)],
                                   input=b, capture_output=True)
                if p.returncode: log(f"audioset {r['ytid']} failed: {p.stderr[-200:]!r}"); continue
                try: dur = sf.info(str(dst)).duration
                except Exception: dur = 10.0
                put(r, rel, dur, AS_LICENCE, r["ytid"], [name_of.get(m, m) for m in r["mids"]])
        os.remove(lp)
        log(f"pass2 {Path(lp).name}: {len(rs)}")
    with ThreadPoolExecutor(a.enc_workers) as ex: list(ex.map(as_file, by_file.items()))

    log(f"AudioSet held-out tenth: {heldout_bucket(rows)} rows moved to test")
    stats = write_out(ev, rows, d, {"fsd_dropped": fsd_drop, "audioset_rows": as_tot, "audioset_label_check": as_check,
                                    "caps": {"train": a.cap_train, "test": a.cap_test}})
    log(f"BUILD_DONE {len(rows)} clips, {stats['hours']} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
