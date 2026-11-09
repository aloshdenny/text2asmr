#!/usr/bin/env bash
# Mac side: create a RunPod pod for T2A v9 (DeepASMR ingest + T3 training), upload this repo's code, start setup and
# the watchdog (removes the pod after 25 idle minutes or T2A_MAX_HOURS). Uses the shared launcher's rp.py for the API
# (key and HF token go in as pod env, never printed).
#   POD_NAME=clardentity-testing-2 scripts/v9pod/launch.sh [gpuTypeId] [COMMUNITY|SECURE]   -> state in scripts/v9pod/pod.env
#   scripts/v9pod/pod.sh "<cmd>"     ~/text2asmr-shared/runpod/rp.py terminate <id>
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../.." && pwd); RP=~/text2asmr-shared/runpod/rp.py
GPU=${1:-"NVIDIA GeForce RTX 4090"}; CLOUD=${2:-COMMUNITY}
# Alosh's rule: pod names carry no project words ("asmr", "t2a", ...); this session's pod is clardentity-testing-2
NAME=${POD_NAME:?set POD_NAME, e.g. POD_NAME=clardentity-testing-2}
IMAGE="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
OUT=$(python3 $RP deploy "$GPU" "$NAME" "$IMAGE" "$CLOUD")
POD=$(echo "$OUT" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
echo "POD=$POD $OUT"; echo "POD=$POD" > "$D/pod.env"
for i in $(seq 1 60); do
  SSH=$(python3 $RP pod "$POD" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("ssh") or "")')
  [ -n "$SSH" ] && break; sleep 10
done
[ -n "$SSH" ] || { echo "no ssh after 10 min; terminating"; python3 $RP terminate "$POD"; exit 1; }
echo "SSH=$SSH" >> "$D/pod.env"; echo "SSH=$SSH"
HOST=${SSH%:*}; PORT=${SSH#*:}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15 -o LogLevel=ERROR"
for i in $(seq 1 30); do ssh $O -p "$PORT" root@"$HOST" true 2>/dev/null && break; sleep 5; done
(cd "$R" && COPYFILE_DISABLE=1 tar czf - --no-mac-metadata --exclude='__pycache__' --exclude='scripts/v9pod/pod.env' text2asmr scripts/*.py scripts/v9pod inference/t2a_v2) | \
  ssh $O -p "$PORT" root@"$HOST" "mkdir -p /workspace/t2a && tar xzf - -C /workspace/t2a"
ssh $O -p "$PORT" root@"$HOST" "cd /workspace/t2a && T2A_MAX_HOURS=${T2A_MAX_HOURS:-9} nohup bash scripts/v9pod/setup.sh >/dev/null 2>&1 &"
echo "setup started; poll: scripts/v9pod/pod.sh 'tail -3 /workspace/t2a/logs/setup.log'"
