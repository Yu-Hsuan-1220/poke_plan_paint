#!/bin/bash
# MiniMax-H3 with no guide image, the pokes in words + caption (h3_ref.py --prompt_style text_struct, 30 steps), then its scores:
#   renders: scripts/h3_sched.sh 4 scripts/h3_text.jobs  (13 picked custom sets, done first, then all 68x2 bench videos,
#            the 9 picked bench clips first)
#   then on one idle GPU: EPE/MSE -> results/bench/h3_text__ref.json, VBench -> results/vbench/h3_text_p{1,4}.json,
#   and VBench of the old arrow baseline for comparison -> results/vbench/h3_ref_p{1,4}.json
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
bash scripts/h3_sched.sh ${MAXW:-4} scripts/h3_text.jobs >> logs/h3_text_sched.log 2>&1
stamp "renders: custom $(find -H outputs/custom/h3_text -name video.mp4 | wc -l)/13, bench $(find -H outputs/bench/h3_text -name video.mp4 | wc -l)/136"
g=$(scripts/wait_free_gpus.sh 1)
stamp "scoring on GPU $g"
[ -f results/bench/h3_text__ref.json ] || CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/h3_text/ref/p1 \
  outputs/bench/h3_text/ref/p4 --out results/bench/h3_text__ref.json >> logs/h3_text_eval.log 2>&1
stamp "EPE done"
for run in h3_text h3_ref; do for n in 1 4; do
  t=${run}_p$n
  [ -f results/vbench/$t.json ] && continue
  mkdir -p /project2/YuHsuanLee/poke_to_video_out/vbench/$t
  [ -e outputs/vbench/$t ] || ln -s /project2/YuHsuanLee/poke_to_video_out/vbench/$t outputs/vbench/$t
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=envs/vbench_pkgs $P src/vbench_eval.py outputs/bench/$run/ref/p$n --tag $t \
    > logs/vbench_$t.log 2>&1
  stamp "VBench $t: $([ -f results/vbench/$t.json ] && echo ok || echo FAILED)"
done; done
stamp "all done"
