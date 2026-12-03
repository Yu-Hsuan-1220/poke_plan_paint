#!/bin/bash
# MiniMax-H3 with rings + structured prompt (h3_ref.py --prompt_style rings_struct, 30 steps), then its scores:
#   renders: scripts/h3_sched.sh 4 scripts/h3_rings.jobs  (13 picked custom sets first, then all 68x2 bench videos,
#            the 9 picked bench clips first)
#   then on one idle GPU: EPE/MSE -> results/bench/h3_rings__ref.json, VBench -> results/vbench/h3_rings_p{1,4}.json,
#   and VBench of the old arrow baseline for comparison -> results/vbench/h3_ref_p{1,4}.json
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
bash scripts/h3_sched.sh ${MAXW:-4} scripts/h3_rings.jobs >> logs/h3_rings_sched.log 2>&1
stamp "renders: custom $(find -H outputs/custom/h3_rings -name video.mp4 | wc -l)/13, bench $(find -H outputs/bench/h3_rings -name video.mp4 | wc -l)/136"
g=$(scripts/wait_free_gpus.sh 1)
stamp "scoring on GPU $g"
[ -f results/bench/h3_rings__ref.json ] || CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/h3_rings/ref/p1 \
  outputs/bench/h3_rings/ref/p4 --out results/bench/h3_rings__ref.json >> logs/h3_rings_eval.log 2>&1
stamp "EPE done"
for run in h3_rings h3_ref; do for n in 1 4; do
  t=${run}_p$n
  [ -f results/vbench/$t.json ] && continue
  mkdir -p /project2/YuHsuanLee/poke_to_video_out/vbench/$t
  [ -e outputs/vbench/$t ] || ln -s /project2/YuHsuanLee/poke_to_video_out/vbench/$t outputs/vbench/$t
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=envs/vbench_pkgs $P src/vbench_eval.py outputs/bench/$run/ref/p$n --tag $t \
    > logs/vbench_$t.log 2>&1
  stamp "VBench $t: $([ -f results/vbench/$t.json ] && echo ok || echo FAILED)"
done; done
stamp "all done"
