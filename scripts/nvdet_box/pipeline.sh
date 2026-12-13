#!/bin/bash
# nvdet rounds 1-2 on a GPU box. Every stage leaves stages/<name>; a rerun skips finished stages.
# The box only reads from the Hub; nvdet_backup.sh (Mac side) mirrors outputs to aoxo/t2a-nvdet.
set -u
W=~/alosh/t2a; cd $W; export HF_TOKEN=$(cat .hf_token); PY=venv/bin/python
mkdir -p stages logs
mark(){ touch stages/$1; echo "STAGE_DONE $1 $(date '+%F %T')"; }
has(){ [ -f stages/$1 ]; }
fail(){ echo "PIPELINE_FAILED $1 $(date '+%F %T')"; exit 1; }
until grep -q VENV_OK logs/venv.log 2>/dev/null; do grep -q "^ERROR:" logs/venv.log && fail venv; sleep 30; done

if ! has prep; then
  if $PY restore_cache.py > logs/restore.log 2>&1; then mark prep
  else
    $PY fetch_nv.py "*/meta.jsonl" "*.md" > logs/nv_meta.log 2>&1 || fail nv_meta
    $PY fetch_nv.py "fsd50k/*" "fsd50k_agreement/*" > logs/nv_dl.log 2>&1 &
    ./cos_fetch.sh > logs/cos.log 2>&1 &
    $PY ds_fetch.py > logs/ds.log 2>&1 &
    $PY asmr_bg_fetch.py > logs/asmr_bg.log 2>&1 &
    [ -d nv_src/emogator/data ] || git clone -q --depth 1 https://github.com/fredbuhl/EmoGator.git nv_src/emogator > logs/emo_clone.log 2>&1
    wait
    for x in "NV_DONE nv_dl" "COS_DONE cos" "DS_DONE ds" "ASMR_DONE asmr_bg"; do set -- $x; grep -q $1 logs/$2.log || fail fetch_$2; done
    $PY link_emogator.py > logs/link.log 2>&1
    $PY nvdet_prep.py --nv nv --asmr asmr_bg --cache nvdet_cache --out nvdet_manifest.jsonl --workers 20 > logs/prep.log 2>&1 || fail prep
    mark prep
    ./shard_cache.sh > logs/shard.log 2>&1 && mark shards
  fi
fi
has r1 || { $PY nvdet_train.py --manifest nvdet_manifest.jsonl --out nvdet_runs/r1 --epochs 8 --workers 10 > logs/train_r1.log 2>&1 && grep -q TRAIN_DONE logs/train_r1.log && mark r1 || fail r1; }
has r1_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r1/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r1.log 2>&1 && mark r1_listen; }
has pool || { $PY vocal_map.py --list pool_r1.tsv --out vm_pool --det nvdet_runs/r1/best.pt --det-thr 0.5 --fetchers 6 --prefetch 10 --tmp $W/dl_pool > logs/pool.log 2>&1; grep -q VOCAL_MAP_DONE logs/pool.log && mark pool || fail pool; }
has pseudo || { $PY nvdet_pseudo.py --rows vm_pool/vocal_map.0of1.jsonl --manifest nvdet_manifest.jsonl --cache nvdet_cache --out nvdet_manifest_r2.jsonl > logs/pseudo.log 2>&1 && mark pseudo || fail pseudo; }
has r2 || { $PY nvdet_train.py --manifest nvdet_manifest_r2.jsonl --out nvdet_runs/r2 --epochs 8 --workers 10 > logs/train_r2.log 2>&1 && grep -q TRAIN_DONE logs/train_r2.log && mark r2 || fail r2; }
has r2_listen || { $PY nvdet_eval_listen.py --ckpt nvdet_runs/r2/best.pt --labels labels/listen_v1/labels.jsonl > logs/listen_r2.log 2>&1 && mark r2_listen; }
echo PIPELINE_DONE $(date '+%F %T')
