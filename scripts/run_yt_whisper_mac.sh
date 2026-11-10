#!/bin/bash
# Whisper T3 data on the Mac (2026-11-10): the research server's disks are full, so YouTube whisper videos are
# downloaded, transcribed and cut into training spans here; only the token shards go to the server.
#   discover_yt_whisper.py -> download_yt_whisper.py (keeps videos <= 25% voiced) -> transcribe_yt_whisper.py
#   -> this loop: build_yt_whisper_windows.py + clean_speech_v2.py (resumable) every 20 min until both are done.
# clean_speech_v2 flags for whispers: no DeepFilterNet (it erased them), raw voice-to-noise >= 15 dB, pauses 12 dB
# under the voice, each window <= 20% voiced.
#   scripts/run_yt_whisper_mac.sh ~/t2a_local/whisper
set -uo pipefail
W="${1:-$HOME/t2a_local/whisper}"
PY="${T2A_PY:-$HOME/.venvs/t2a/bin/python}"
cd "$(dirname "$0")/.."
while :; do
  last=1; for f in "$W"/transcribe_*.log; do grep -q TRANSCRIBE_DONE "$f" 2>/dev/null || last=0; done   # sharded transcribers
  "$PY" scripts/build_yt_whisper_windows.py --work "$W" --out "$W/windows.jsonl"
  PYTHONUNBUFFERED=1 "$PY" scripts/clean_speech_v2.py --manifest "$W/windows.jsonl" --local-audio "$W/audio" --out "$W/data" \
    --device cpu --vram-gb 0 --no-clean --min-clean-vnr 15 --quiet-db 12 --pause-edges --spans-only --max-voiced 0.2 \
    --hours 400 --creator-cap-h 3 --dl-workers 2 2>&1 | grep -vE "Warn|warn|deprecat|pkg_resources|AudioMetaData|^\s*$"
  [ "$last" = 1 ] && break
  sleep 1200
done
echo WHISPER_DATA_DONE
