#!/bin/bash
# Mirror nvdet outputs from the GPU box to aoxo/t2a-nvdet every 10 min (the box only has a read token).
# Small outputs -> models/ results/ manifests/ logs/ stages/; cache shards once, when the box has packed them.
set -u
BOX=${BOX:?set BOX=user@gpu-box}; R=alosh/t2a; M=~/t2a_local/nvdet_mirror
mkdir -p $M/{work,cache}
while true; do
  rsync -a --timeout=120 -e "ssh -o ConnectTimeout=20 -o BatchMode=yes" \
    --include='nvdet_runs/***' --include='vm_pool/***' --include='vm_listen/***' --include='logs/***' --include='stages/***' \
    --include='nvdet_manifest*.jsonl' --include='pool_r1.tsv' --include='asmr_bg.txt' --exclude='*' \
    $BOX:$R/ $M/work/ 2>>$M/backup.err
  if [ -f $M/work/stages/shards ] && [ ! -f $M/cache/.uploaded ]; then
    rsync -a --partial --timeout=300 -e "ssh -o BatchMode=yes" $BOX:$R/cache_shards/ $M/cache/ 2>>$M/backup.err && touch $M/cache/.pulled
  fi
  # write token from the macOS Keychain only (never sent to the box); falls back to the Mac's default HF login
  T=$(security find-generic-password -s hf-t2a-nvdet-write -w 2>/dev/null || true)
  HF_TOKEN=${T:-$(cat ~/.cache/huggingface/token)} python3 - <<'PY' 2>>$M/backup.err
import os, pathlib
from huggingface_hub import HfApi
api = HfApi(); R = "aoxo/t2a-nvdet"; M = pathlib.Path(os.path.expanduser("~/t2a_local/nvdet_mirror"))
w = M / "work"
for src, dst, pat in [("nvdet_runs", "models", None), ("vm_pool", "results/vm_pool", None), ("vm_listen", "results/vm_listen", None),
                      ("logs", "logs", None), ("stages", "stages", None), (".", "manifests", ["nvdet_manifest*.jsonl", "pool_r1.tsv", "asmr_bg.txt"])]:
    p = w / src
    if p.exists() and any(p.iterdir()):
        api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(p), path_in_repo=dst, allow_patterns=pat,
                          commit_message=f"backup {dst}")
lab = M / "labels"
if lab.exists(): api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(lab), path_in_repo="labels", commit_message="backup labels")
c = M / "cache"
if (c / ".pulled").exists() and not (c / ".uploaded").exists():
    api.upload_folder(repo_id=R, repo_type="dataset", folder_path=str(c), path_in_repo="cache", allow_patterns=["*.tar"], commit_message="prepared clip cache")
    (c / ".uploaded").touch()
    for t in c.glob("*.tar"): t.unlink()
print("BACKUP_OK", flush=True)
PY
  date '+%F %T backed up' >> $M/backup.log
  grep -q PIPELINE_DONE $M/work/logs/pipeline.log 2>/dev/null && [ -f $M/cache/.uploaded ] && { echo BACKUP_FINAL >> $M/backup.log; break; }
  sleep 600
done
