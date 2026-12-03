#!/bin/bash
# Wan-based methods for the 13 picked annotated poke sets (src/qual_select.py), next to the caption model's pick
# (same render seed k; zfeat uses the same ZipMo plan). "Ours" in the figure = the caption model's pick itself. The 9 picked Pexels clips already have all of them.
#   B0, B1, Vanilla, zfeat -> outputs/custom/<method>/<id>/k<k>
# NW workers (each GPU idle >= 60 s, team rule) walk the same job list and share it via claim files.
# MiniMax-H3 runs separately: scripts/h3_sched.sh 2 scripts/qual_h3.jobs.
cd "$(dirname "$0")/.." || exit 1
P=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python
NW=${NW:-2}
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
ZF="outputs/train/openvid_zfeat_high/ckpt_last.pt outputs/train/openvid_zfeat_low/ckpt_last.pt"
JOBS=("src/render_baselines_custom.py --method b0"
      "src/render_baselines_custom.py --method b1"
      "src/render_baselines_custom.py --method vanilla"
      "src/render_custom.py --picked --K 5 --ckpt $ZF --out outputs/custom/zfeat")
worker() {  # $1 = GPU
  for j in "${JOBS[@]}"; do
    stamp "GPU $1: $j"
    CUDA_VISIBLE_DEVICES=$1 $P $j >> logs/qual_wan_gpu$1.log 2>&1 || stamp "GPU $1: FAILED ($j)"
  done
  stamp "worker on GPU $1 done"
}
for i in $(seq $NW); do
  g=$(scripts/wait_free_gpus.sh 1)
  worker $g &
  sleep 120
done
wait
n() { find -H outputs/custom/$1 -path "*/k*/video.mp4" -newer scripts/qual_wan.sh 2>/dev/null | wc -l; }
stamp "all done (new videos): b0 $(n b0), b1 $(n b1), vanilla $(n vanilla), zfeat $(n zfeat)"
