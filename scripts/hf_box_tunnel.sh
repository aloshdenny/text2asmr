#!/bin/bash
# Keep the Hub relay up on this Mac and reverse-tunnel it to the GPU box (box sees it on 127.0.0.1:18080).
BOX=${BOX:?set BOX=user@gpu-box}; L=~/t2a_local/hfproxy; mkdir -p $L
cd "$(dirname "$0")"
pgrep -f hf_auth_proxy.py >/dev/null || (nohup python3 hf_auth_proxy.py >> $L/proxy.log 2>&1 < /dev/null &)
while true; do
  caffeinate -i ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -R 127.0.0.1:18080:127.0.0.1:18080 "$BOX" >> $L/tunnel.log 2>&1
  echo "$(date '+%F %T') tunnel dropped, retrying" >> $L/tunnel.log; sleep 20
  pgrep -f hf_auth_proxy.py >/dev/null || (nohup python3 hf_auth_proxy.py >> $L/proxy.log 2>&1 < /dev/null &)
done
