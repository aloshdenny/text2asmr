#!/usr/bin/env bash
# Pod side, once: deps + the idle watchdog. Leaves logs/setup_DONE.
set -uo pipefail
W=/workspace/t2a; cd $W; mkdir -p logs
exec >> logs/setup.log 2>&1
echo "=== setup $(date -u) ==="
touch /workspace/KEEPALIVE
pgrep -f watchdog.py >/dev/null || nohup python watchdog.py > logs/watchdog.log 2>&1 &
apt-get update -qq && apt-get install -y -qq ffmpeg > /dev/null
pip install -q uv
uv pip install --system -q "transformers==4.46.3" scikit-learn scipy soundfile "pyarrow<20" "huggingface_hub[hf_transfer]" || { echo SETUP_FAILED; exit 1; }
python -c "import soundfile as sf, torch; print(sf.__libsndfile_version__, sf.available_subtypes('OGG'), torch.__version__, torch.cuda.get_device_name(0))"
mkdir -p csv; G=http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv
for f in class_labels_indices balanced_train_segments unbalanced_train_segments eval_segments; do curl -sfL $G/$f.csv -o csv/$f.csv || { echo SETUP_FAILED csv; exit 1; }; done
curl -sfL https://raw.githubusercontent.com/audioset/ontology/master/ontology.json -o csv/as_ontology.json || { echo SETUP_FAILED onto; exit 1; }
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^HF_TOKEN=" | xargs)
for f in labels/dev.csv labels/eval.csv metadata/dev_clips_info_FSD50K.json metadata/eval_clips_info_FSD50K.json; do
  curl -sfL -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/$f -o csv/fsd_$(basename $f) || { echo SETUP_FAILED fsd; exit 1; }; done
ls -la csv
touch logs/setup_DONE; echo "=== setup done $(date -u) ==="
