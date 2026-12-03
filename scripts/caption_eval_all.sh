#!/bin/bash
# Everything after training the caption-conditioned main (openvid_cap_{high,low}), one scheduler so that no two jobs
# grab the same freed GPU:
#   1. Pexels bench (planner p1/p4 + oracle, cap_text = Gemini caption / cap_fixed = fixed prompt), 408 videos
#   2. our 54 annotated poke sets, K=3, with the annotators' notes as English captions -> outputs/custom/cap
#   3. CoTracker eval of the bench -> results/bench/cap_{text,fixed}__{planner,oracle}.json
# Workers (GPU idle >= 60 s each, team rule) loop over the jobs in this order and share them via claim files.
# Workers already running from scripts/bench_caption.sh count toward NW (pass EXISTING=<n>).
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
CK="outputs/train/openvid_cap_high/ckpt_last.pt outputs/train/openvid_cap_low/ckpt_last.pt"
NW=${NW:-3}
EXISTING=${EXISTING:-0}
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for r in bench/cap_text bench/cap_fixed custom/cap; do
  mkdir -p /project2/YuHsuanLee/poke_to_video_out/$r
  [ -e outputs/$r ] || ln -s /project2/YuHsuanLee/poke_to_video_out/$r outputs/$r
done
JOBS=("cap_text planner" "cap_fixed planner" "cap_text oracle" "cap_fixed oracle" "custom")
CEMB=data/captions/custom_action_embeds.pt

worker() {  # $1 = GPU
  for j in "${JOBS[@]}"; do
    read -r run cond <<<"$j"
    if [ "$run" = custom ]; then
      if [ ! -f $CEMB ] && mkdir logs/.embed_custom.lock 2>/dev/null; then
        CUDA_VISIBLE_DEVICES=$1 $P src/embed_captions.py data/captions/custom_action.jsonl >> logs/embed_captions.log 2>&1
      fi
      until [ -f $CEMB ]; do sleep 20; done
      CUDA_VISIBLE_DEVICES=$1 $P src/render_custom.py --ckpt $CK --captions $CEMB --K 3 --out outputs/custom/cap \
        >> logs/render_custom_cap_gpu$1.log 2>&1
      continue
    fi
    cap=""; [ $run = cap_text ] && cap="--captions data/captions/pexels_action_embeds.pt"
    CUDA_VISIBLE_DEVICES=$1 $P src/bench_pexels.py render --ckpt $CK --cond $cond --out outputs/bench/$run $cap \
      >> logs/bench_render_${run}_gpu$1.log 2>&1
  done
  stamp "worker on GPU $1 done"
}

nbench() { find -H outputs/bench/cap_text outputs/bench/cap_fixed -path "*/k0/video.mp4" 2>/dev/null | wc -l; }
ncustom() { find -H outputs/custom/cap -path "*/k2/video.mp4" 2>/dev/null | wc -l; }
for i in $(seq $((NW - EXISTING))); do
  [ "$(nbench)" -ge 408 ] && [ "$(ncustom)" -ge 54 ] && break
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "worker $i on GPU $g (bench $(nbench)/408, custom $(ncustom)/54)"
  worker $g &
  sleep 120  # let it take its memory before looking for the next GPU
done
wait
until [ "$(nbench)" -ge 408 ] && [ "$(ncustom)" -ge 54 ]; do sleep 60; done  # the bench_caption.sh worker
stamp "renders done: bench $(nbench)/408, custom $(ncustom)/54"

g=$(scripts/wait_free_gpus.sh 1)
stamp "eval on GPU $g"
for r in cap_text cap_fixed; do
  CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/$r/planner/p1 outputs/bench/$r/planner/p4 \
    --out results/bench/${r}__planner.json >> logs/bench_eval_caption.log 2>&1
  CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/$r/oracle/all \
    --out results/bench/${r}__oracle.json >> logs/bench_eval_caption.log 2>&1
done
stamp "eval done"
