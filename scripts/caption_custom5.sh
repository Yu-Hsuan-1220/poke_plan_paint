#!/bin/bash
# Replaces caption_eval_all.sh / caption_followup.sh (custom renders raised to K=5 on 12-01, the user allowed 5 GPUs):
#   - Pexels bench eval (CoTracker) as soon as all 408 bench videos exist -> results/bench/cap_{text,fixed}__*.json
#   - our 54 annotated poke sets with the caption model, K=5 (k0-k2 = the main method's plans, k3-k4 extra)
#     -> outputs/custom/cap
# At most MAXG of our GPU jobs at a time (the 3 bench renders still running count); each new job waits for a GPU
# idle >= 60 s (team rule).
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
CK="outputs/train/openvid_cap_high/ckpt_last.pt outputs/train/openvid_cap_low/ckpt_last.pt"
CEMB=data/captions/custom_action_embeds.pt
MAXG=${MAXG:-5}
K=5
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
nbench() { find -H outputs/bench/cap_text outputs/bench/cap_fixed -path "*/k0/video.mp4" 2>/dev/null | wc -l; }
ncustom() { find -H outputs/custom/cap -path "*/k$((K - 1))/video.mp4" 2>/dev/null | wc -l; }
myjobs() { pgrep -u "$USER" -f "src/(bench_pexels|render_custom|embed_captions).py" | wc -l; }
benchrend() { pgrep -u "$USER" -f "src/bench_pexels.py render" | wc -l; }

bench_eval() {  # $1 = GPU
  for r in cap_text cap_fixed; do
    CUDA_VISIBLE_DEVICES=$1 $P src/bench_pexels.py eval outputs/bench/$r/planner/p1 outputs/bench/$r/planner/p4 \
      --out results/bench/${r}__planner.json >> logs/bench_eval_caption.log 2>&1
    CUDA_VISIBLE_DEVICES=$1 $P src/bench_pexels.py eval outputs/bench/$r/oracle/all \
      --out results/bench/${r}__oracle.json >> logs/bench_eval_caption.log 2>&1
  done
  stamp "bench eval done (GPU $1)"
}

custom_worker() {  # $1 = GPU; reruns render_custom until every set has K videos (sets claimed by others are skipped)
  if [ ! -f $CEMB ] && mkdir logs/.embed_custom.lock 2>/dev/null; then
    CUDA_VISIBLE_DEVICES=$1 $P src/embed_captions.py data/captions/custom_action.jsonl >> logs/embed_captions.log 2>&1
  fi
  until [ -f $CEMB ]; do sleep 20; done
  while [ "$(ncustom)" -lt 54 ]; do
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$1 $P src/render_custom.py --ckpt $CK --captions $CEMB --K $K --out outputs/custom/cap \
      >> logs/render_custom_cap_gpu$1.log 2>&1
    [ $(( $(date +%s) - t0 )) -lt 300 ] && sleep 120  # nothing left for us right now: others hold the claims
  done
  stamp "custom worker on GPU $1 done"
}

eval_started=0
[ -f results/bench/cap_fixed__oracle.json ] && eval_started=1
while true; do
  bench_ready=0; [ "$(nbench)" -ge 408 ] && [ "$(benchrend)" -eq 0 ] && bench_ready=1
  if [ "$eval_started" = 1 ] && [ "$(ncustom)" -ge 54 ]; then break; fi
  ncw=$(pgrep -u "$USER" -f "src/render_custom.py" | wc -l)
  want_custom=0; [ "$(ncustom)" -lt 54 ] && [ $((ncw + $(ncustom))) -lt 54 ] && want_custom=1
  want_eval=0; [ $bench_ready = 1 ] && [ $eval_started = 0 ] && want_eval=1
  if [ "$(myjobs)" -lt "$MAXG" ] && [ $((want_custom + want_eval)) -gt 0 ]; then
    g=$(scripts/wait_free_gpus.sh 1)
    bench_ready=0; [ "$(nbench)" -ge 408 ] && [ "$(benchrend)" -eq 0 ] && bench_ready=1
    if [ $bench_ready = 1 ] && [ $eval_started = 0 ]; then
      stamp "bench eval on GPU $g (bench $(nbench)/408)"
      bench_eval $g &
      eval_started=1
    else
      stamp "custom worker on GPU $g (custom $(ncustom)/54 sets done, $(myjobs) jobs running)"
      custom_worker $g &
    fi
    sleep 120  # let it take its memory before looking for the next GPU
  else
    sleep 60
  fi
done
wait
stamp "all done: bench eval + custom $(ncustom)/54"
