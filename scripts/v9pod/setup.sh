#!/usr/bin/env bash
# Pod side, once after launch: idle watchdog first, then deps and the Chatterbox weights. Leaves logs/setup_DONE.
set -uo pipefail
W=/workspace/t2a; cd $W; mkdir -p logs
exec >> logs/setup.log 2>&1
echo "=== setup $(date -u) ==="
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive
touch /workspace/KEEPALIVE
pgrep -f watchdog.py >/dev/null || T2A_MAX_HOURS=${T2A_MAX_HOURS:-9} nohup python scripts/v9pod/watchdog.py > logs/watchdog.log 2>&1 &
apt-get update -qq && apt-get install -y -qq ffmpeg > /dev/null
pip install -q uv
uv pip install --system -q "chatterbox-tts==0.1.6" "torchvision==0.21.0" peft soxr av "pyarrow<20" "huggingface_hub[hf_transfer]" librosa || { echo SETUP_FAILED; exit 1; }
python -c "
import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))
from chatterbox.tts import ChatterboxTTS; ChatterboxTTS.from_pretrained('cuda'); print('warm')
" || { echo SETUP_FAILED; exit 1; }
rm -rf /root/.cache/uv /root/.cache/pip
touch logs/setup_DONE; echo "=== setup done $(date -u) ==="
