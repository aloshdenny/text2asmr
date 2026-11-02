#!/usr/bin/env bash
# Pod side: build events -> upload (background) -> speech rows if any -> train v9-base -> upload ckpt -> remove the pod.
# Rerun with speech/: UPLOAD_EVENTS=0 (events/ is already on the Hub; the seeded build picks the same clips),
# CKPT_DST=v9_base_speech_ckpt (a new folder; v9_base_ckpt stays as it is).
set -uo pipefail
W=/workspace/t2a; B=/workspace/base_ds; O=/workspace/${CKPT_DST:-v9_base_ckpt}; cd $W; mkdir -p logs
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^(HF_TOKEN|RUNPOD_API_KEY|RUNPOD_POD_ID)=" | xargs)
if [ ! -f logs/BUILD_DONE ]; then
  python build_base_events.py --ontology ontology_v2.json --csv-dir csv --out $B --work /workspace/work \
    --cap-train ${CAP_TRAIN:-1500} --cap-test ${CAP_TEST:-200} --dl-workers 8 --enc-workers 16 > logs/build.log 2>&1 \
    && touch logs/BUILD_DONE || { echo BUILD_FAILED >> logs/run.log; exit 1; }
fi
rm -rf /workspace/work
UP=
if [ "${UPLOAD_EVENTS:-1}" = 1 ]; then nohup python upload_hub.py events $B > logs/upload_events.log 2>&1 & UP=$!
else echo UPLOAD_EVENTS_DONE skipped > logs/upload_events.log; fi
python fetch_speech.py --out $B --per-tar ${SPEECH_PER_TAR:-10} > logs/speech.log 2>&1
M="$B/events/manifest.jsonl"; [ -s $B/speech/manifest.jsonl ] && M="$M $B/speech/manifest.jsonl"
if [ ! -f logs/TRAIN_DONE ]; then
  python train_clap_v9.py --stage base --init laion/clap-htsat-unfused --ontology ontology_v2.json --events $M --out $O \
    --max-steps ${STEPS:-6000} --batch 48 --workers 14 > logs/train.log 2>&1 && touch logs/TRAIN_DONE || echo TRAIN_FAILED >> logs/run.log
fi
if [ -f logs/TRAIN_DONE ]; then
  cp logs/train.log logs/build.log logs/speech.log $O/ 2>/dev/null; cp $B/events/stats.json $O/events_stats.json
  python upload_hub.py ckpt $O ${CKPT_DST:-v9_base_ckpt} > logs/upload_ckpt.log 2>&1 && touch logs/CKPT_UP
fi
[ -n "$UP" ] && wait $UP
echo "ALL_DONE $(date -u)" >> logs/run.log
[ -f logs/CKPT_UP ] && grep -q UPLOAD_EVENTS_DONE logs/upload_events.log && [ -z "${KEEP_POD:-}" ] && runpodctl remove pod $RUNPOD_POD_ID
