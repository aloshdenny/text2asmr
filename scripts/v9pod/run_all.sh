#!/usr/bin/env bash
# Pod side, the whole speech/ build in one process chain (so the watchdog never sees an idle gap between steps):
# wait for setup -> DeepASMR metadata -> content screen -> ingest (final screen only) -> finalize -> upload speech/.
# Leaves RUN_ALL_DONE or RUN_ALL_FAILED <step> in logs/run_all.log.
#   nohup bash scripts/v9pod/run_all.sh &
set -uo pipefail
W=/workspace/t2a; V=/workspace/v9; cd $W; mkdir -p logs $V/meta
exec >> logs/run_all.log 2>&1
fail() { echo "RUN_ALL_FAILED $1 $(date -u)"; exit 1; }
echo "=== run_all $(date -u) ==="
until [ -f logs/setup_DONE ]; do grep -q SETUP_FAILED logs/setup.log 2>/dev/null && fail setup; sleep 10; done
# ssh shells do not inherit the container env: take the HF token (for the upload) from PID 1, never printed
export $(tr '\0' '\n' < /proc/1/environ | grep '^HF_TOKEN=')
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=60 PYTHONUNBUFFERED=1
python -c "from huggingface_hub import hf_hub_download as d; d('Leying/DeepASMR-dataset', 'DeepASMR_metadata.jsonl', repo_type='dataset', local_dir='$V/meta')" || fail metadata
python scripts/screen_deepasmr.py --meta $V/meta/DeepASMR_metadata.jsonl --out $V/screen_final.jsonl || fail screen
md5sum $V/screen_final.jsonl
# a killed run leaves its pool workers behind (and the container's memory limit then kills every restart): clear them
n=0
until python scripts/ingest_deepasmr.py --screen $V/screen_final.jsonl --out $V --shards 31-499 --prefetch 2 --workers 8; do
  n=$((n + 1)); [ $n -gt 20 ] && fail ingest
  echo restart; pkill -9 -f '^python scripts/[i]ngest_deepasmr'; sleep 5
done
python scripts/finalize_deepasmr.py --ingest $V --out $V/final --screen $V/screen_final.jsonl --min-vnr 15 || fail finalize
python scripts/upload_v9_speech.py --final $V/final --ingest $V --readme scripts/v9pod/README_speech.md || fail upload
echo "RUN_ALL_DONE $(date -u)"
