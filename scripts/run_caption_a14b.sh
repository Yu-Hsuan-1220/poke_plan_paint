#!/bin/bash
# Caption-conditioned main: same recipe as openvid_hybrid_{high,low} (scripts/run_openvid_a14b.sh) + per-clip action
# captions (src/caption_gemini.py -> src/embed_captions.py), fixed prompt with prob. 0.2. Trained from scratch.
# Each expert starts on its own GPU as soon as one has been idle >= 60 s (team rule); checkpoints go to /project2.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
CAPS=data/captions/openvid_action_embeds.pt
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

until [ -f $CAPS ]; do sleep 30; done
for e in high low; do
  run=openvid_cap_$e
  d=/project2/YuHsuanLee/poke_to_video_out/train/$run
  mkdir -p $d
  [ -e outputs/train/$run ] || ln -s $d outputs/train/$run
  [ -f outputs/train/$run/ckpt_last.pt ] && grep -q DONE logs/train_$run.log 2>/dev/null && continue
  g=$(scripts/wait_free_gpus.sh 1)
  stamp "train $run on GPU $g"
  resume=""; [ -f outputs/train/$run/ckpt_last.pt ] && resume=--resume
  CUDA_VISIBLE_DEVICES=$g $P src/train.py --run $run --clips data/clips_a14b_openvid --mode hybrid --expert $e \
    --steps 4000 --save_every 500 --captions $CAPS --cap_drop 0.2 $resume >> logs/train_$run.log 2>&1 &
  sleep 90  # let it reserve its memory before looking for the next GPU
done
wait
stamp "training done"
