#!/bin/bash
# Ablation "no adapter": the caption model (openvid_cap_*, hybrid = y-injection + disp/occ adapter) retrained with
# --mode y, i.e. only the Wan-Move-style injection of the moved first-frame features into the condition latent y
# (no zero-init disp/occ Conv3d). Same recipe otherwise: 4000 steps per expert, captions with --cap_drop 0.2.
#   1. train openvid_cap_y_{high,low}, each expert on its own GPU idle >= 60 s (team rule)
#   2. Pexels bench with each clip's caption: planner p1/p4 + oracle (204 videos), up to $NW workers
#   3. EPE / MSE -> results/bench/cap_y__{planner,oracle}.json; VBench -> results/vbench/cap_y_{planner_p1,planner_p4,oracle}.json
# Checkpoints, videos and VBench work dirs live on /project2 (symlinked from outputs/). Rerunnable: finished steps
# are skipped, an interrupted training resumes from ckpt_last.pt.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
O=/project2/YuHsuanLee/poke_to_video_out
CAPS=data/captions/openvid_action_embeds.pt
BCAPS=data/captions/pexels_action_embeds.pt
NW=${NW:-3}
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
link() { mkdir -p "$O/$1"; [ -e "outputs/$1" ] || ln -s "$O/$1" "outputs/$1"; }

# 1. training
for e in high low; do
  run=openvid_cap_y_$e
  link train/$run
  grep -q DONE logs/train_$run.log 2>/dev/null && [ -f outputs/train/$run/ckpt_last.pt ] && continue
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "train $run on GPU $g"
  resume=""; [ -f outputs/train/$run/ckpt_last.pt ] && resume=--resume
  CUDA_VISIBLE_DEVICES=$g $P src/train.py --run $run --clips data/clips_a14b_openvid --mode y --expert $e \
    --steps 4000 --save_every 500 --captions $CAPS --cap_drop 0.2 $resume >> logs/train_$run.log 2>&1 &
  sleep 120  # let it reserve its memory before looking for the next GPU
done
wait
for e in high low; do
  grep -q DONE logs/train_openvid_cap_y_$e.log || { stamp "training of $e did not finish, see logs/train_openvid_cap_y_$e.log"; exit 1; }
done
stamp "training done"

# 2. Pexels bench renders (claim files inside bench_pexels.py let several workers share one --out)
link bench/cap_y
CK="outputs/train/openvid_cap_y_high/ckpt_last.pt outputs/train/openvid_cap_y_low/ckpt_last.pt"
ndone() { find -H outputs/bench/cap_y -path "*/k0/video.mp4" 2>/dev/null | wc -l; }
worker() {  # $1 = GPU
  for cond in planner oracle; do
    CUDA_VISIBLE_DEVICES=$1 $P src/bench_pexels.py render --ckpt $CK --cond $cond --out outputs/bench/cap_y \
      --captions $BCAPS >> logs/bench_render_cap_y_gpu$1.log 2>&1
  done
  stamp "render worker on GPU $1 done"
}
for i in $(seq $NW); do
  [ "$(ndone)" -ge 204 ] && break
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "render worker $i on GPU $g ($(ndone)/204 videos done)"
  worker $g &
  sleep 120
done
wait
stamp "renders done: $(ndone)/204"

# 3. scores on one idle GPU
g=$(scripts/wait_free_gpus.sh 1)
stamp "eval on GPU $g"
[ -f results/bench/cap_y__planner.json ] || CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval \
  outputs/bench/cap_y/planner/p1 outputs/bench/cap_y/planner/p4 --out results/bench/cap_y__planner.json >> logs/bench_eval_cap_y.log 2>&1
[ -f results/bench/cap_y__oracle.json ] || CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval \
  outputs/bench/cap_y/oracle/all --out results/bench/cap_y__oracle.json >> logs/bench_eval_cap_y.log 2>&1
stamp "EPE done"
for j in "planner_p1 planner/p1" "planner_p4 planner/p4" "oracle oracle/all"; do
  read -r tag src <<<"$j"; t=cap_y_$tag
  [ -f results/vbench/$t.json ] && continue
  link vbench/$t
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=envs/vbench_pkgs $P src/vbench_eval.py outputs/bench/cap_y/$src --tag $t \
    > logs/vbench_$t.log 2>&1
  stamp "VBench $t: $([ -f results/vbench/$t.json ] && echo ok || echo FAILED)"
done
stamp "all done"
