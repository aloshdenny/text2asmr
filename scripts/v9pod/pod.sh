#!/usr/bin/env bash
# Run a command on the v9 pod (touches /workspace/KEEPALIVE for the watchdog).
#   pod.sh "<cmd>"     pod.sh --get <remote> <local>     pod.sh --put <local...> <remote_dir>
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); . "$D/pod.env"
HOST=${SSH%:*}; PORT=${SSH#*:}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15 -o LogLevel=ERROR"
if [ "${1:-}" = "--get" ]; then scp $O -P "$PORT" -q -r root@"$HOST":"$2" "$3"; exit; fi
if [ "${1:-}" = "--put" ]; then shift; dst=${@: -1}; set -- "${@:1:$#-1}"; scp $O -P "$PORT" -q "$@" root@"$HOST":"$dst"; exit; fi
ssh $O -p "$PORT" root@"$HOST" "touch /workspace/KEEPALIVE; $1"
