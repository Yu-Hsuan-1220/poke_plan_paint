#!/bin/bash
# Pexels bench for the caption-conditioned main (openvid_cap_{high,low}): planner p1/p4 + oracle, K=1, same seeds as
# main, rendered twice: cap_text (each clip's Gemini action caption) and cap_fixed (the fixed prompt). Up to $NW
# workers, each on a GPU idle >= 60 s, share the work through claim files; then CoTracker eval on one idle GPU.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
CK="outputs/train/openvid_cap_high/ckpt_last.pt outputs/train/openvid_cap_low/ckpt_last.pt"
CAPS=data/captions/pexels_action_embeds.pt
NW=${NW:-3}
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for r in cap_text cap_fixed; do
  mkdir -p /project2/YuHsuanLee/poke_to_video_out/bench/$r
  [ -e outputs/bench/$r ] || ln -s /project2/YuHsuanLee/poke_to_video_out/bench/$r outputs/bench/$r
done
JOBS=("cap_text planner" "cap_fixed planner" "cap_text oracle" "cap_fixed oracle")

worker() {  # $1 = GPU
  for j in "${JOBS[@]}"; do
    read -r run cond <<<"$j"
    cap=""; [ $run = cap_text ] && cap="--captions $CAPS"
    CUDA_VISIBLE_DEVICES=$1 $P src/bench_pexels.py render --ckpt $CK --cond $cond --out outputs/bench/$run $cap \
      >> logs/bench_render_${run}_gpu$1.log 2>&1
  done
  stamp "worker on GPU $1 done"
}

ndone() { find -H outputs/bench/cap_text outputs/bench/cap_fixed -path "*/k0/video.mp4" 2>/dev/null | wc -l; }
for i in $(seq $NW); do
  [ "$(ndone)" -ge 408 ] && break
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "worker $i on GPU $g ($(ndone)/408 videos done)"
  worker $g &
  sleep 120  # let it take its memory before looking for the next GPU
done
wait
stamp "renders done: $(ndone)/408"

g=$(scripts/wait_free_gpus.sh 1)
stamp "eval on GPU $g"
for r in cap_text cap_fixed; do
  CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/$r/planner/p1 outputs/bench/$r/planner/p4 \
    --out results/bench/${r}__planner.json >> logs/bench_eval_caption.log 2>&1
  CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/$r/oracle/all \
    --out results/bench/${r}__oracle.json >> logs/bench_eval_caption.log 2>&1
done
stamp "eval done"
