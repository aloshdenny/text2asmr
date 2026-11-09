"""CLAP v9 on the research server: fine-tune v9-base (aoxo/clap-ft-data v9_base_ckpt/best) with v8.6's recipe and rows
(fused v7.9 targets for v8.6's selection, same people, same blocklists, 4000 steps, batch 48, mix as v8.6 plus 15%
event rows), then score v9, v9-base and v8.6 on the same held-out people (train_clap_v8.py --eval-only, the v8.6
yardstick) and on the base dataset's event test split (train_clap_v9.py --eval-only).

  run_clap_v9.py            the first run (v9_base_ckpt -> ft/, events/ only on the Hub then)
  run_clap_v9.py speech     the rerun whose v9-base saw speech/ (v9_base_speech_ckpt -> ft_speech/, models v9s and
                            v9sbase); every model, v8.6 and the first run's included, is rescored on events + speech test"""
import glob, json, random, shutil, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
TAG = sys.argv[1] if len(sys.argv) > 1 else ""; S = f"_{TAG}" if TAG else ""; NEW = "v9s" if TAG else "v9"
T = Path("D:/t2a/tmp/v84"); W = Path("D:/t2a/clap_v9"); C = W / "code"; F = Path("D:/t2a/fused"); DS = W / f"ds{S}"
py = sys.executable
REPLAY_PER_LEAF = 150


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def gpu_free_gb() -> float:
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    used, total = map(float, o.split(",")); return (total - used) / 1024


from huggingface_hub import HfApi, hf_hub_download, snapshot_download
api = HfApi()
# 1. v9-base checkpoint(s)


def get_base(folder: str) -> Path:
    d = W / folder.replace("v9_base", "base").replace("_ckpt", "")
    if not (d / folder / "best" / "leaf_head.pt").exists():
        snapshot_download("aoxo/clap-ft-data", repo_type="dataset", allow_patterns=[f"{folder}/best/*"], local_dir=str(d))
    return d / folder / "best"


base = get_base(f"v9_base{S}_ckpt")
# 2. v8.6's targets (the file run_v86.py wrote was cleaned up; rebuilt the same way)
fz = W / "fused_v86.jsonl"
if not fz.exists():
    need = {l.strip() for l in open(T / "need_v86.txt", encoding="utf-8") if l.strip()}
    with open(fz, "w", encoding="utf-8") as fh:
        for l in open(F / "merged_v79" / "fused.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["uid"] in need: fh.write(json.dumps({"uid": r["uid"], "probs": r["probs"]}) + "\n")
# 3. event rows: every test row, and a replay slice of train (<= REPLAY_PER_LEAF per leaf) for fine-tuning
R = "aoxo/t2a-base-ds"
files = set(api.list_repo_files(R, repo_type="dataset"))
manifests = []
for part in ("events", "speech"):
    if f"{part}/manifest.jsonl" not in files: continue
    out = DS / part / "manifest.jsonl"
    if part == "speech" and not out.exists():         # clips are tar members: fetch_speech.py extracts the rows it takes
        subprocess.run([py, str(C / "fetch_speech.py"), "--out", str(DS), "--cap", str(REPLAY_PER_LEAF), "--cap-test", "200",
                        "--per-tar", "25"], check=True)
        if out.exists(): log(f"speech: {sum(1 for _ in open(out, encoding='utf-8'))} rows")
    if not out.exists():
        rows = [json.loads(l) for l in open(hf_hub_download(R, f"{part}/manifest.jsonl", repo_type="dataset"), encoding="utf-8")]
        rnd = random.Random(0); rnd.shuffle(rows); have = Counter(); take = []
        for r in rows:
            if r.get("split", "train") == "test": take.append(r); continue
            if any(have[l] < REPLAY_PER_LEAF for l in r["ontology_ids"]): take.append(r); have.update(r["ontology_ids"])
        take = [r for r in take if r["path"] in files]

        def get(r):
            for k in range(6):
                try: return hf_hub_download(R, r["path"], repo_type="dataset", local_dir=str(DS))
                except Exception: time.sleep(15 * 2 ** k)
        with ThreadPoolExecutor(16) as ex: got = list(ex.map(get, take))
        take = [r for r, g in zip(take, got) if g]
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for r in take: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"{part}: {len(take)} rows ({Counter(r.get('split', 'train') for r in take)})")
    manifests.append(str(out))
clips = sorted({str(Path(f).parents[1]) for f in glob.glob("D:/t2a/pool*/pool_*/clips")})
HUM = sorted(glob.glob(str(T / "humans_v86" / "*.jsonl")))
V8 = ["--fused", str(fz), "--humans", *HUM, "--clips", *clips, "--trigger-manifest", str(T / "trigger_manifest.jsonl"),
      "--external", "D:/t2a/gate_ext48/clips.json",
      "--exclude", str(F / "blocked_uids.txt"), str(F / "blocked_recordings.txt"), str(F / "site_blocked_uids.txt"), str(F / "broken_clips.txt")]
ONT = ["--ontology", str(C / "ontology_v2.json"), "--events", *manifests]


def run(name, script, args):
    while gpu_free_gb() < 10: log(f"waiting for 10 GB free VRAM ({gpu_free_gb():.1f} free)"); time.sleep(120)
    log(f"START {name}")
    r = subprocess.run([py, str(C / script), *args])
    log(f"END {name} rc={r.returncode}")
    if r.returncode: sys.exit(r.returncode)


ft = W / f"ft{S}"
if not (ft / "TRAIN_DONE").exists():
    run("train_v9", "train_clap_v9.py", ["--stage", "finetune", "--init", str(base), *ONT, *V8, "--out", str(ft),
                                         "--mix", "0.17,0.34,0.34,0.15", "--human-weight", "3", "--max-steps", "4000",
                                         "--batch", "48", "--lr", "1e-5", "--warmup", "150", "--eval-every", "250",
                                         "--workers", "12", "--max-vram-gb", "9"])
    (ft / "TRAIN_DONE").write_text("ok")
# same yardstick as v8.6 (its eval_v86 rows): train_clap_v8.py --eval-only reads head.pt
for name, ck in ((NEW, ft / "best"), (f"{NEW}base", base)):
    if not (W / f"eval_{name}" / "preds_test.npz").exists():
        run(f"eval_{name}", "train_clap_v8.py", ["--init", str(ck), "--eval-only", "--save-preds", "--out", str(W / f"eval_{name}"), *V8,
                                                  "--workers", "12", "--max-vram-gb", "9"])
# event test split: leaf AP (v9, v9-base) and legacy AP (all three)
EV = [(NEW, ft / "best"), (f"{NEW}base", base), ("v86", Path("D:/t2a/clap_v86/best"))]
if TAG: EV[2:2] = [("v9", W / "ft" / "best"), ("v9base", None)]
for name, ck in EV:
    if not (W / f"events{S}_{name}" / "preds_events_test.npz").exists():
        if ck is None: ck = get_base("v9_base_ckpt")     # D: is nearly full: fetched for this eval only, then removed
        run(f"events_{name}", "train_clap_v9.py", ["--stage", "base", "--eval-only", "--init", str(ck), *ONT, "--out", str(W / f"events{S}_{name}")])
        if TAG and name == "v9base": shutil.rmtree(W / "base")
log("V9_ALL_DONE")
