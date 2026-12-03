#!/bin/bash
# rerun of the two round-3 warpvid_struct jobs that hit OOM (both had been put on the same GPU: the first had not
# allocated yet when the second checked). Second job waits until the first worker holds GPU memory.
cd "$(dirname "$0")/.." || exit 1
PY=/project2/YuHsuanLee/envs/h3/bin/python
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
pids=()
for id in aac7a291c0_ab28f522032c 0e30a523ac_b9f85a3356b9; do
  g=$(scripts/wait_free_gpus.sh 1); stamp "GPU $g: $id warpvid_struct 43"
  ( CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 $PY src/h3_probe.py --id $id --variants warpvid_struct --seed 43 --steps 30 \
      >> logs/h3_probe_gpu$g.log 2>&1; stamp "GPU $g: $id warpvid_struct seed 43 rc $?" ) &
  until [ "$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 5000 ]; do sleep 20; done
done
wait
stamp "round done"
