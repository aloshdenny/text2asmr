#!/bin/bash
# Second copy on the Mac: mirror small nvdet outputs from the GPU box every 10 min.
# The Hub copy is made by the box itself (nvdet_box/box_backup.sh through hf_auth_proxy.py).
set -u
BOX=${BOX:?set BOX=user@gpu-box}; R=alosh/t2a; M=~/t2a_local/nvdet_mirror
mkdir -p $M/{work,cache}
while true; do
  rsync -a --timeout=120 -e "ssh -o ConnectTimeout=20 -o BatchMode=yes" \
    --include='nvdet_runs/***' --include='vm_pool/***' --include='vm_listen/***' --include='logs/***' --include='stages/***' \
    --include='nvdet_manifest*.jsonl' --include='pool_r1.tsv' --include='asmr_bg.txt' --exclude='*' \
    $BOX:$R/ $M/work/ 2>>$M/backup.err
  date '+%F %T mirrored' >> $M/backup.log
  grep -q PIPELINE_DONE $M/work/logs/pipeline.log 2>/dev/null && { echo BACKUP_FINAL >> $M/backup.log; break; }
  sleep 600
done
