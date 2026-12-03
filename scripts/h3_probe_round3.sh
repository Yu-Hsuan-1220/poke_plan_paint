#!/bin/bash
# probe round 3: warped-frame motion reference (warpvid_struct) on 4 sets where rings leaked, and the seed
# dependence of the rings leak (rings_struct, cows, seeds 44-46). 3 workers, each on an idle GPU (>= 60 s, team rule).
cd "$(dirname "$0")/.." || exit 1
PY=/project2/YuHsuanLee/envs/h3/bin/python
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
run() {  # gpu, then "id variant seed" triples
  local g=$1; shift
  while [ $# -gt 0 ]; do
    CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 $PY src/h3_probe.py --id $1 --variants $2 --seed $3 --steps 30 \
      >> logs/h3_probe_gpu$g.log 2>&1
    stamp "GPU $g: $1 $2 seed $3 rc $?"; shift 3
  done
}
J1="b9e67165b5_d7854e73d830 warpvid_struct 43 be31d0c2f9_1f8df42509a3 warpvid_struct 43"
J2="aac7a291c0_ab28f522032c warpvid_struct 43 0e30a523ac_b9f85a3356b9 warpvid_struct 43"
J3="b9e67165b5_d7854e73d830 rings_struct 44 b9e67165b5_d7854e73d830 rings_struct 45 b9e67165b5_d7854e73d830 rings_struct 46"
for j in "$J1" "$J2" "$J3"; do
  g=$(scripts/wait_free_gpus.sh 1); stamp "GPU $g: $j"
  run $g $j &
  sleep 150
done
wait
stamp "round done"
