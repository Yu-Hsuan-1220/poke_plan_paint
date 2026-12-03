#!/bin/bash
# GPU-etiquette scheduler for multi-GPU render workers (default: src/h3_ref.py; see the env overrides below).
#   bash scripts/h3_sched.sh MAXW JOBFILE
# JOBFILE: one job per line, "EXPECTED<TAB>OUT<TAB>extra h3_ref.py args" (EXPECTED = number of videos when done).
# A worker is launched only on a GPU that has had no compute process and < 1000 MiB used for >= 60 s straight,
# with >= 250 GB host RAM available (each worker pins ~130 GB of weights). Workers of one job share its OUT and
# split the clips through claim files; a worker that dies (e.g. someone grabbed the GPU) is replaced later.
# At most MAXW of my workers run at once. Exits when every job has EXPECTED videos (or after 6 failed workers).
cd /project/YuHsuanLee/poke_to_video
MAXW=$1; JOBFILE=$2
W=/project2/YuHsuanLee/hf/MiniMax-H3
# env overrides (defaults = the H3 baseline): PY, SCRIPT, WARM=1 (page-cache the H3 weights before a launch),
# DONE (path suffix, under OUT, of the file that marks one finished item)
PY=${PY:-/project2/YuHsuanLee/envs/h3/bin/python}
SCRIPT=${SCRIPT:-src/h3_ref.py}
WARM=${WARM:-1}
DONE=${DONE:-k0/video.mp4}
declare -A since pid_gpu pid_job pid_t0 adopted jobdone
fails=0
log() { echo "[$(date '+%m-%d %T')] $*"; }
ndone() { find -H "$1" -path "*/$DONE" 2>/dev/null | wc -l; }
mapfile -t JOBS < "$JOBFILE"
# adopt workers of these jobs that are already running (e.g. after a scheduler restart)
for p in $(pgrep -u "$(id -u)" -f "^$PY $SCRIPT --out"); do
  g=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  for j in "${!JOBS[@]}"; do
    IFS=$'\t' read -r exp out args <<<"${JOBS[$j]}"
    if tr '\0' ' ' < /proc/$p/cmdline | grep -q -- "--out $out "; then
      pid_gpu[$p]=$g; pid_job[$p]=$j; pid_t0[$p]=$(stat -c %Y /proc/$p); adopted[$p]=1
      log "adopted running worker $p on GPU $g for job $j"
    fi
  done
done
while true; do
  now=$(date +%s)
  for p in "${!pid_gpu[@]}"; do  # reap finished workers
    if ! kill -0 "$p" 2>/dev/null; then
      if [ -n "${adopted[$p]}" ]; then rc=0; else wait "$p"; rc=$?; fi  # not our child: exit code unknown
      log "worker $p (GPU ${pid_gpu[$p]}, job ${pid_job[$p]}) exited rc=$rc after $(( (now - pid_t0[$p]) / 60 )) min"
      [ $rc -ne 0 ] && fails=$((fails + 1))
      if [ $rc -eq 0 ] && [ -z "${adopted[$p]}" ]; then  # a clean exit = the worker found nothing left to claim
        nw=0; for q in "${!pid_job[@]}"; do [ "$q" != "$p" ] && [ "${pid_job[$q]}" = "${pid_job[$p]}" ] && nw=$((nw + 1)); done
        [ $nw -eq 0 ] && { jobdone[${pid_job[$p]}]=1; log "job ${pid_job[$p]} has nothing left to render"; }
      fi
      unset "pid_gpu[$p]" "pid_job[$p]" "pid_t0[$p]"
    fi
  done
  [ $fails -ge 6 ] && { log "too many failed workers, stopping (running: ${!pid_gpu[*]})"; exit 1; }
  # which job needs another worker?
  need=-1; alldone=1
  for j in "${!JOBS[@]}"; do
    IFS=$'\t' read -r exp out args <<<"${JOBS[$j]}"
    [ -n "${jobdone[$j]}" ] && continue
    d=$(ndone "$out"); [ "$d" -lt "$exp" ] && alldone=0
    nw=0; for p in "${!pid_job[@]}"; do [ "${pid_job[$p]}" = "$j" ] && nw=$((nw + 1)); done
    if [ $need -lt 0 ] && [ $((d + nw)) -lt "$exp" ]; then need=$j; fi
  done
  if [ $alldone = 1 ]; then [ ${#pid_gpu[@]} -eq 0 ] && { log "all jobs done"; exit 0; }; sleep 30; continue; fi
  if [ $need -lt 0 ] || [ ${#pid_gpu[@]} -ge "$MAXW" ]; then sleep 30; continue; fi
  # idle-GPU bookkeeping: GPU = first GPU with no compute process and < 1000 MiB for >= 60 s straight
  scan() {
    local now=$(date +%s) busy mine=" ${pid_gpu[*]} " idx mem uuid
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
    GPU=""
    while IFS=', ' read -r idx mem uuid; do
      if [ "$mem" -lt 1000 ] && ! grep -q "$uuid" <<<"$busy" && [[ "$mine" != *" $idx "* ]]; then
        [ -z "${since[$idx]}" ] && since[$idx]=$now
        [ -z "$GPU" ] && [ $((now - since[$idx])) -ge 60 ] && GPU=$idx
      else
        unset "since[$idx]"
      fi
    done < <(nvidia-smi --query-gpu=index,memory.used,uuid --format=csv,noheader,nounits)
  }
  scan
  avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ -n "$GPU" ] && [ "$avail" -ge 250 ]; then
    # Warm the page cache first (~30 s when warm, up to 40 min when cold). The GPU seen above is usually taken
    # by the time a cold warm-up ends, so afterwards keep scanning (fresh 60 s idle rule) for up to 15 min and
    # launch on the first GPU that qualifies, while the weights are still in the page cache.
    if [ "$WARM" = 1 ]; then
      t=$(date +%s)
      cat $W/transformer_ref/*.safetensors $W/text_encoder/*.safetensors $W/vae/*.safetensors \
        $W/audio_vae/*.safetensors > /dev/null
      [ $(( $(date +%s) - t )) -gt 120 ] && log "page cache was cold ($(( $(date +%s) - t ))s)"
      unset since; declare -A since; t=$(date +%s); GPU=""
      while [ -z "$GPU" ] && [ $(( $(date +%s) - t )) -lt 900 ]; do sleep 10; scan; done
      [ -z "$GPU" ] && { log "no idle GPU within 15 min of the warm-up, retrying"; continue; }
    fi
    IFS=$'\t' read -r exp out args <<<"${JOBS[$need]}"
    lf=logs/$(basename "$SCRIPT" .py)_$(basename "$out")_gpu${GPU}_$(date +%m%d_%H%M).log
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 \
      $PY $SCRIPT --out "$out" $args > "$lf" 2>&1 &
    p=$!; pid_gpu[$p]=$GPU; pid_job[$p]=$need; pid_t0[$p]=$(date +%s)
    log "launched worker $p on GPU $GPU for job $need ($out, $(ndone "$out")/$exp done, ${avail} GB RAM free) -> $lf"
    unset "since[$GPU]"
  fi
  sleep 10
done
