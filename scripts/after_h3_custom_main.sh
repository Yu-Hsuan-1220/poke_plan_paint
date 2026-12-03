#!/bin/bash
# wait for the H3 full-bench scheduler to finish, then render the hand-annotated pokes with the main method
cd /project/YuHsuanLee/poke_to_video
while pgrep -f "h3_sched.sh 3 .*h3_jobs_full" > /dev/null; do sleep 60; done
echo "[$(date '+%m-%d %T')] H3 scheduler finished, starting custom main"
PY=/home_nfs/YuHsuanLee/miniconda3/envs/p2v/bin/python SCRIPT=src/render_custom.py WARM=0 DONE=k2/video.mp4 \
  bash scripts/h3_sched.sh 3 logs/custom_main_jobs.tsv
