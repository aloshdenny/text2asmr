# Pull prepared clips + manifest back from the Hub (aoxo/t2a-nvdet cache/) instead of re-fetching and re-decoding the sources.
import os, sys, tarfile, glob
from huggingface_hub import snapshot_download, HfApi
W = os.path.expanduser("~/alosh/t2a")
names = [f for f in HfApi().list_repo_files("aoxo/t2a-nvdet", repo_type="dataset") if f.startswith("cache/")]
if not any(n.endswith(".tar") for n in names): print("NO_CACHE"); sys.exit(3)
snapshot_download("aoxo/t2a-nvdet", repo_type="dataset", local_dir=f"{W}/hub", allow_patterns=["cache/*", "manifests/*"], max_workers=8)
for t in sorted(glob.glob(f"{W}/hub/cache/*.tar")):
    with tarfile.open(t) as tf: tf.extractall(W)
    os.remove(t)
os.replace(f"{W}/hub/manifests/nvdet_manifest.jsonl", f"{W}/nvdet_manifest.jsonl")
print("CACHE_RESTORED")
