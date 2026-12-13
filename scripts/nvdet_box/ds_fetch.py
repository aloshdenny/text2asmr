import os, json
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
W = os.path.expanduser("~/alosh/t2a"); OUT = f"{W}/nv/disfluencyspeech"
want = {json.loads(l)["file"] for l in open(f"{OUT}/meta.jsonl")}
files = [s.rfilename for s in HfApi().dataset_info("amaai-lab/DisfluencySpeech").siblings if s.rfilename.endswith(".parquet")]
n = 0
for f in sorted(files):
    p = hf_hub_download("amaai-lab/DisfluencySpeech", f, repo_type="dataset", local_dir=f"{W}/ds_dl")
    split = os.path.basename(f).split("-")[0]
    for r in pq.read_table(p).to_pylist():
        a = r["audio"]; rel = f"audio/{split}/{os.path.basename(a.get('path') or '')}"
        if rel in want:
            os.makedirs(os.path.dirname(f"{OUT}/{rel}"), exist_ok=True); open(f"{OUT}/{rel}", "wb").write(a["bytes"]); n += 1
    os.remove(p)
print("DS_DONE", n, "of", len(want))
