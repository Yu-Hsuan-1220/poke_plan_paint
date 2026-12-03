#!/bin/bash
# Baselines for the 13 picked annotated poke sets (src/qual_select.py; the 9 picked Pexels clips already have them):
#   B0 / B1 (src/render_baselines_custom.py, one GPU each) -> outputs/custom/{b0,b1}/<id>/k<k>/video.mp4
#   MiniMax-H3 Ref2VA (src/h3_ref.py --custom --ref_edge 768 = the bench setting, 2 workers via h3_sched.sh) -> outputs/custom/h3/<id>/k0/video.mp4
# Each GPU idle >= 60 s first (team rule); at most 4 of our GPUs.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
bash scripts/h3_sched.sh 2 scripts/qual_h3.jobs > logs/qual_h3_sched.log 2>&1 &
sleep 150  # let the H3 scheduler take its GPUs first
for m in b0 b1; do
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "$m on GPU $g"
  (CUDA_VISIBLE_DEVICES=$g $P src/render_baselines_custom.py --method $m > logs/qual_$m.log 2>&1; stamp "$m done (rc $?)") &
  sleep 120
done
wait
stamp "all done: b0 $(find -H outputs/custom/b0 -name video.mp4 | wc -l)/13, b1 $(find -H outputs/custom/b1 -name video.mp4 | wc -l)/13, h3 $(find -H outputs/custom/h3 -name video.mp4 | wc -l)/13"
