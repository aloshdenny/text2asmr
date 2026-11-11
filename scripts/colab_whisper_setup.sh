#!/bin/bash
# One-time setup of a fresh Colab runtime for clean_speech_v2.py (free T4s get reclaimed: run_yt_whisper_colab.sh
# re-runs this whenever /content/venv is missing). torch 2.6 + Chatterbox 0.1.7 as on the research server.
set -e
mkdir -p /content/w/audio /content/w/data /content/code
[ -x /content/venv/bin/python ] && /content/venv/bin/python -c "import chatterbox" 2>/dev/null && exit 0
uv venv -q /content/venv
P=/content/venv/bin/python
uv pip install -q --python $P torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install -q --python $P --no-deps chatterbox-tts==0.1.7
uv pip install -q --python $P transformers==4.46.3 tokenizers==0.20.3 peft==0.13.2 diffusers==0.29.0 resemble-perth==1.0.1 \
  s3tokenizer==0.3.0 conformer==0.3.2 omegaconf safetensors "setuptools<81" librosa huggingface-hub==0.36.2 soundfile einops "ml_dtypes>=0.5"
command -v ffmpeg >/dev/null || apt-get install -y -qq ffmpeg >/dev/null
$P -c "import torch, chatterbox; assert torch.cuda.is_available(); print('colab env ok', torch.__version__)"
