#!/bin/bash
# VBench / VBench-I2V of the caption-conditioned main (openvid_cap_{high,low}) on the Pexels bench:
# cap_text (Gemini caption) and cap_fixed (fixed prompt), planner p1 / p4 and oracle -> results/vbench/cap_*.json.
# 3 GPU workers (each GPU idle >= 60 s, team rule) share the 6 jobs via mkdir claims; work dirs live on /project2.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
NW=${NW:-3}
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
JOBS=()
for r in cap_text cap_fixed; do
  JOBS+=("${r}_planner_p1 outputs/bench/$r/planner/p1" "${r}_planner_p4 outputs/bench/$r/planner/p4" "${r}_oracle outputs/bench/$r/oracle/all")
done
CL=logs/.vbench_cap_claims; rm -rf $CL; mkdir -p $CL
for j in "${JOBS[@]}"; do
  read -r tag _ <<<"$j"
  mkdir -p /project2/YuHsuanLee/poke_to_video_out/vbench/$tag
  [ -e outputs/vbench/$tag ] || ln -s /project2/YuHsuanLee/poke_to_video_out/vbench/$tag outputs/vbench/$tag
done
worker() {  # $1 = GPU
  for j in "${JOBS[@]}"; do
    read -r tag src <<<"$j"
    [ -f results/vbench/$tag.json ] && continue
    mkdir $CL/$tag 2>/dev/null || continue
    stamp "GPU $1: start $tag"
    CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=envs/vbench_pkgs $P src/vbench_eval.py $src --tag $tag > logs/vbench_$tag.log 2>&1
    [ -f results/vbench/$tag.json ] && stamp "GPU $1: done $tag" || stamp "GPU $1: FAILED $tag (logs/vbench_$tag.log)"
  done
}
for i in $(seq $NW); do
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "worker $i on GPU $g"
  worker $g &
  sleep 90  # let it take its memory before looking for the next GPU
done
wait
stamp "all done"
