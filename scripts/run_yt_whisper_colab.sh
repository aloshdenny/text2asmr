#!/bin/bash
# Whisper T3 data with the cleaning on a Colab GPU (2026-11-11): the Mac builds the windows from the transcripts,
# pushes windows.jsonl and the audio of recordings Colab has not cleaned yet, keeps one clean_speech_v2.py running
# there, and pulls the shards back into <work>/data. Colab's /content/w/data is the authoritative output (resumable
# via done_recordings.txt); seed it from <work>/data before the first run. The pyin voicing check runs here on the Mac's
# cores (window_voicing.py -> voiced.jsonl): on Colab's 2 vCPUs it was the whole cost and left the GPU idle.
#   COLABSSH=.../colabssh scripts/run_yt_whisper_colab.sh ~/t2a_local/whisper
set -uo pipefail
W="${1:-$HOME/t2a_local/whisper}"; C="${COLABSSH:?path to the colabssh wrapper}"
PY="${T2A_PY:-$HOME/.venvs/t2a/bin/python}"
cd "$(dirname "$0")/.."
while :; do
  # a reclaimed free runtime comes back empty: rebuild the env, re-seed the data dir from the Mac's copy, push the code
  if ! "$C" 'test -x /content/venv/bin/python && nvidia-smi >/dev/null'; then
    "$C" 'bash -s' < scripts/colab_whisper_setup.sh | tail -1
    "$C" --rsync -a "$W/data/" colab:/content/w/data/
    git ls-files 'text2asmr/*.py' 'scripts/*.py' | "$C" --rsync -a --files-from=- ./ colab:/content/code/
  fi
  "$PY" scripts/build_yt_whisper_windows.py --work "$W" --out "$W/windows.jsonl"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 "$PY" scripts/window_voicing.py --manifest "$W/windows.jsonl" --audio "$W/audio" --out "$W/voiced.jsonl" --workers 4 | tail -1
  "$C" --rsync -a "colab:/content/w/data/done_recordings.txt" "$W/colab_done.txt" 2>/dev/null
  "$PY" - "$W" > "$W/colab_push.txt" <<'P'
import json, sys
w = sys.argv[1]
done = {l.strip().split("|", 1)[-1] for l in open(f"{w}/colab_done.txt")} if __import__("os").path.exists(f"{w}/colab_done.txt") else set()
print("\n".join(sorted({json.loads(l)["source"] for l in open(f"{w}/windows.jsonl")} - done)))
P
  "$C" --rsync -a --ignore-existing --files-from="$W/colab_push.txt" "$W/audio/" colab:/content/w/audio/
  "$C" --rsync -a "$W/windows.jsonl" "$W/voiced.jsonl" colab:/content/w/
  "$C" 'pgrep -f "^/content/venv/bin/python -u scripts/clean_speech_v2" >/dev/null || (cd /content/code && setsid nohup /content/venv/bin/python -u scripts/clean_speech_v2.py --manifest /content/w/windows.jsonl --local-audio /content/w/audio --out /content/w/data --device cuda --vram-gb 12 --no-clean --min-clean-vnr 15 --quiet-db 12 --pause-edges --spans-only --max-voiced 0.2 --voiced-file /content/w/voiced.jsonl --hours 400 --creator-cap-h 3 --dl-workers 2 < /dev/null >> /content/w/clean.log 2>&1 &)'
  "$C" --rsync -a --exclude 'shard_*.pt.tmp' colab:/content/w/data/ "$W/data/"
  echo "$(date +%T) pushed $(wc -l < "$W/colab_push.txt") recordings | $(ls "$W"/data/shard_*.pt | wc -l) shards | $("$C" 'tail -1 /content/w/clean.log' | cut -c1-160)"
  sleep 600
done
