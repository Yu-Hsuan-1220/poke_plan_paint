#!/bin/bash
# one probe round: each argument is a quoted "id variant..." list run by one worker on its own idle GPU
# (idle >= 60 s, team rule). Extra h3_probe.py args via PROBE_ARGS (e.g. "--steps 30").
cd "$(dirname "$0")/.." || exit 1
PY=/project2/YuHsuanLee/envs/h3/bin/python
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for job in "$@"; do
  read -r id vs <<<"$job"
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "GPU $g: $id $vs"
  (CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 $PY src/h3_probe.py --id $id --variants $vs $PROBE_ARGS \
     >> logs/h3_probe_gpu$g.log 2>&1; stamp "GPU $g done (rc $?): $id $vs") &
  sleep 150  # let it take the GPU before looking for the next one
done
wait
stamp "round done"
