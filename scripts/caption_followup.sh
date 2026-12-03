#!/bin/bash
# Takes over the GPU slot of the old scripts/bench_caption.sh worker (bench jobs only) once it exits:
# 1. as soon as the Pexels bench has all 408 videos -> its CoTracker eval (results/bench/cap_{text,fixed}__*.json),
#    so the bench numbers do not wait for the custom renders
# 2. then a 3rd render_custom worker for outputs/custom/cap (shares the work with caption_eval_all.sh via claims)
# Same team rule: a GPU idle >= 60 s. Keeps the total at 3 GPUs.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
CK="outputs/train/openvid_cap_high/ckpt_last.pt outputs/train/openvid_cap_low/ckpt_last.pt"
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
nbench() { find -H outputs/bench/cap_text outputs/bench/cap_fixed -path "*/k0/video.mp4" 2>/dev/null | wc -l; }
while kill -0 1260808 2>/dev/null; do sleep 30; done
stamp "old bench worker exited (bench $(nbench)/408)"
until [ "$(nbench)" -ge 408 ]; do sleep 30; done
g=$(scripts/wait_free_gpus.sh 1)
stamp "bench eval on GPU $g"
for r in cap_text cap_fixed; do
  CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/$r/planner/p1 outputs/bench/$r/planner/p4 \
    --out results/bench/${r}__planner.json >> logs/bench_eval_caption.log 2>&1
  CUDA_VISIBLE_DEVICES=$g $P src/bench_pexels.py eval outputs/bench/$r/oracle/all \
    --out results/bench/${r}__oracle.json >> logs/bench_eval_caption.log 2>&1
done
stamp "bench eval done; render_custom worker on GPU $g"
until [ -f data/captions/custom_action_embeds.pt ]; do sleep 20; done
CUDA_VISIBLE_DEVICES=$g $P src/render_custom.py --ckpt $CK --captions data/captions/custom_action_embeds.pt --K 3 \
  --out outputs/custom/cap >> logs/render_custom_cap_gpu$g.log 2>&1
stamp "render_custom worker done"
