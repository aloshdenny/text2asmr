import sys, os
from huggingface_hub import snapshot_download
W = os.path.expanduser("~/alosh/t2a")
snapshot_download("aoxo/t2a-nonverbal-public", repo_type="dataset", local_dir=f"{W}/nv", allow_patterns=sys.argv[1:], max_workers=8)
print("NV_DONE", sys.argv[1:], flush=True)
