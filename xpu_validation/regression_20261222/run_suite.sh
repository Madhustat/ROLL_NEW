#!/usr/bin/env bash
# XPU regression suites for the combined branch, on 2 Intel XPUs, one case at a time. Before each case: wait for free GPUs,
# clean caches / checkpoints / outputs / temp, health check. During: watchdog (time limit, stalled log, xe kernel fault).
# After: kill leftovers, 10 min cool-down if a GPU fault appeared, health check.
# Usage: ./run_suite.sh <core|lora|offload_ckpt|vl> [case ...]   (no cases = every case in <suite>/topology.list)
# Results: $WORK/results.tsv, logs: $WORK/runs/<case>/. Create $WORK/STOP to stop after the current case.
# Runs in the background by default (output: $WORK/suite.out); SUITE_FG=1 keeps it in the foreground. RESUME=1 skips
# cases whose latest result is PASS. One suite at a time.
# RLVR PASS = "pipeline complete", rc 0 and every step finished ("pipeline step N finished") or skipped by ROLL itself
# ("Current step will be skipped": all responses masked by max_len_mask/difficulty_mask; shown as PASS(...)).
# Settings (environment): see README.md.
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
SUITE_NAME=${1:-}; [ -n "$SUITE_NAME" ] && [ -f "$ROOT/$SUITE_NAME/topology.list" ] || { echo "usage: $0 <core|lora|offload_ckpt|vl> [case ...]"; exit 2; }
shift; SUITE=$ROOT/$SUITE_NAME
WORK=${WORK:-$HOME/roll_xpu_regression/work_$SUITE_NAME}
if [ -z "${SUITE_DETACHED:-}" ] && [ -z "${SUITE_FG:-}" ]; then
  mkdir -p $WORK; SUITE_DETACHED=1 WORK=$WORK setsid nohup "$ROOT/run_suite.sh" $SUITE_NAME "$@" >> $WORK/suite.out 2>&1 < /dev/null &
  echo "suite started in the background (pid $!); follow: tail -f $WORK/suite.out; results: $WORK/results.tsv; stop: touch $WORK/STOP"
  exit 0
fi
LOCK=/tmp/roll_xpu_regression_$USER.pid
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v pp=$PPID '$3 ~ /bash$/ && $4 ~ /run_suite[a-z_]*\.sh$/ && $1 != me && $2 != me && $1 != pp {print $1}')
[ -n "$OTHER" ] && { echo "another suite is running (pid $OTHER), not starting"; exit 1; }
echo $$ > $LOCK
ROLL_DIR=${ROLL_DIR:-$(cd "$ROOT/../.." && pwd)}
case $SUITE_NAME in
  vl) MODELS_DIR=${MODELS_DIR:-/madhu_Roll/vl_check_20261216/models}; DATA_DIR=${DATA_DIR:-/madhu_Roll/vl_check_20261216/data}
      RAY_OBJ_BYTES=${RAY_OBJ_BYTES:-8000000000};;
  offload_ckpt) CKPT_STEP=${CKPT_STEP:-2};;
esac
MOE_MODEL_DIR=${MOE_MODEL_DIR:-/madhu_Roll/roll_xpu_fsdp2_moe_diff_20261204/moe/models/Qwen3-30B-A3B-shrunk-2l-8e}
JUDGE_MODEL_DIR=${JUDGE_MODEL_DIR:-/madhu_Roll/xpu_explicit_device_placement_20261111/hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}
VENV=${VENV:-/madhu_Roll/stage1_20261102/venv}
ONECCL_LIB=${ONECCL_LIB:-/madhu_Roll/oneccl_2022_0_0/x/oneccl-2022.0.0.data/data/lib}
MODELS_DIR=${MODELS_DIR:-/madhu_Roll/stage1_20261102/roll_work/models}
DATA_DIR=${DATA_DIR:-/madhu_Roll/stage1_20261102/roll_work/data}
EXTRA_DATA_DIR=${EXTRA_DATA_DIR:-/madhu_Roll/stage1_20261102/data}
RAY_TMP=/tmp/ray_xpu_regr RAY_PORT=6397 MIN_FREE_GB=40 MIN_RAM_GB=${MIN_RAM_GB:-10}
SUITE_TMP=${SUITE_TMP:-/tmp/xpu_regr_tmp}
mkdir -p $WORK/runs $WORK/configs $WORK/out $WORK/cache $WORK/hf_home $SUITE_TMP $WORK/rw
ln -sfn $MODELS_DIR $WORK/rw/models; ln -sfn $DATA_DIR $WORK/rw/data; ln -sfn $EXTRA_DATA_DIR $WORK/rw/extra_data
ln -sfn $ROLL_DIR/examples/config $WORK/config
RES=$WORK/results.tsv; [ -s $RES ] || printf "time\texample\tresult\trc\tsteps\tseconds\tgpu_faults\thealth\tplacement\terror\n" > $RES

[ $SUITE_NAME = core ] && KS=/madhu_Roll/xpu_explicit_device_placement_20261111/cache/hf_kernels || KS=/madhu_Roll/lora_check_20261216/work/cache/hf_kernels
KERNELS_SEED=${KERNELS_SEED:-$KS}
[ -n "$(ls -A $WORK/cache/hf_kernels 2>/dev/null)" ] || { mkdir -p $WORK/cache/hf_kernels; cp -r $KERNELS_SEED/. $WORK/cache/hf_kernels/ 2>/dev/null; }
for f in $SUITE/configs/*.yaml; do
  sed -e "s#__MODELS_DIR__#$MODELS_DIR#g" -e "s#__DATA_DIR__#$DATA_DIR#g" -e "s#__OUT_DIR__#$WORK/out#g" -e "s#__MOE_MODEL_DIR__#$MOE_MODEL_DIR#g" -e "s#__JUDGE_MODEL_DIR__#$JUDGE_MODEL_DIR#g" $f > $WORK/configs/$(basename $f)
done
CREL=$(python3 -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" $WORK/configs $ROLL_DIR/examples)

ENVV=(env -i HOME="$HOME" USER="$USER" PATH="$VENV/bin:/opt/intel/oneapi/compiler/2026.1/bin:/usr/bin:/bin" VIRTUAL_ENV=$VENV
  LD_LIBRARY_PATH=$VENV/lib LD_PRELOAD=$ONECCL_LIB/libccl.so.2:$ONECCL_LIB/libccl.so.1 PYTHONPATH=${EXTRA_PYTHONPATH:+$EXTRA_PYTHONPATH:}$ROLL_DIR
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TMPDIR=$SUITE_TMP HF_HOME=$WORK/hf_home HF_HUB_OFFLINE=1
  XDG_CACHE_HOME=$WORK/cache/xdg TRITON_CACHE_DIR=$WORK/cache/triton TORCHINDUCTOR_CACHE_DIR=$WORK/cache/inductor
  KERNELS_CACHE=$WORK/cache/hf_kernels CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=8589934592
  CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=8589934592 RAY_TMPDIR=$RAY_TMP RAY_ADDRESS=127.0.0.1:$RAY_PORT RAY_DEDUP_LOGS=0
  ROLL_WORK=$WORK/rw ROLL_REPO=$ROLL_DIR ${EXTRA_ENV:-})

clean() { rm -rf $WORK/rw/output $WORK/rw/tensorboard $WORK/rw/render $WORK/rw/profiler; [ -n "${KEEP_CKPT:-}" ] || rm -rf $WORK/rw/checkpoints
  rm -rf $WORK/hf_home/datasets $WORK/hf_home/modules $WORK/out/* $WORK/cache/xdg $WORK/cache/triton $WORK/cache/inductor $SUITE_TMP/* $RAY_TMP; mkdir -p $SUITE_TMP; }
health() { "${ENVV[@]}" timeout 150 python $ROOT/health_check.py 2>&1 | grep -q "HEALTH OK"; }
gpu_busy() { local p; for p in /proc/[0-9]*; do case " ${IGNORE_GPU_PIDS:-} " in *" ${p#/proc/} "*) continue;; esac; ls -l $p/fd 2>/dev/null | grep -q /dev/dri && { echo 1; return; }; done; echo 0; }
ours() { /usr/bin/grep -l "SUITE_MARKER=$1" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3; }
kill_ours() { local p; for p in $(ours "$1"); do kill -TERM $p 2>/dev/null; done; sleep 10
  for p in $(ours "$1"); do kill -9 $p 2>/dev/null; done; sleep 5; }
CUR=""
on_signal() { echo "$(date +%T) suite stopped by signal${CUR:+ during $CUR}, cleaning up"; [ -n "$CUR" ] && kill_ours $CUR; clean; rm -f $LOCK; exit 1; }
trap on_signal TERM INT HUP
trap 'rm -f $LOCK' EXIT
faults_since() { sudo -n dmesg 2>/dev/null | python3 -c "
import sys,re,time
up=float(open('/proc/uptime').read().split()[0]); boot=time.time()-up; t0=float(sys.argv[1])
x=[time.strftime('%H:%M:%S',time.localtime(boot+float(m.group(1))))+' '+l[l.find('xe 0000')+3:l.find('xe 0000')+15]+' '+l[l.find('GT0:')+5:].strip()[:40]
   for l in sys.stdin if (m:=re.match(r'\[\s*(\d+\.\d+)\]',l)) and boot+float(m.group(1))>=t0 and 'xe 0000' in l and re.search('reset|CAT|Fault resp|wedged|timedout',l)]
print(' | '.join(dict.fromkeys(x)) or 'none')" "$1"; }

summarize() {  # summarize <run dir> <result> <stop reason>: keep only what validates the result, a few KB
  local O=$1 L=$1/run.log S=$1/summary.txt
  { echo "result: $2 (stopped: $3)"; cat $O/meta.txt
    echo "--- placement (worker: physical XPU) ---"
    sed 's/\x1b\[[0-9;]*m//g' $L | grep -oE "\[[A-Za-z_-]+-[0-9]+-G[0-9]+ [0-9]+ / [0-9]+\]\[PID [0-9]+\] XPU placement: .*" | sort -u
    echo "--- oneCCL narrow-mask warnings ---"; grep -c "narrow device affinity" $L
    echo "--- steps ---"; python3 $ROOT/rlvr_metrics.py $L 2>/dev/null | tail -24
    grep -c "pipeline complete" $L | sed 's/^/pipeline complete lines: /'
    echo "--- peak GPU memory per worker (GB, from ROLL's own log) ---"
    sed 's/\x1b\[[0-9;]*m//g' $L | grep -E "_end_onload, memory allocated" \
      | sed -E 's/.*\[([A-Za-z_-]+-[0-9]+-G[0-9]+) .*\] ([A-Za-z_/]+), .*max reserved \(GB\): ([0-9.]+).*/\1 \2 max_reserved=\3/' | sort -u | tail -12
    echo "--- errors ---"; sed 's/\x1b\[[0-9;]*m//g' $L | grep -E "Error|Exception|Traceback|SIGSEGV|SIGABRT" | grep -vE "pynvml|UserWarning|triton_bundler" | sort -u | head -30
    echo "--- last 40 lines (noise removed) ---"
    sed 's/\x1b\[[0-9;]*m//g' $L | grep -vE "file_system_monitor|shm_broadcast|perf_utils|Per-operation|Time range|_DATA|RemoteBatch|remote_protocol|^\s*$" | tail -40 | cut -c1-300
  } > $S 2>/dev/null
}

run_one() {  # run_one <name> <launcher> <config> <kind> <steps> <limit> <stall> [keep_ckpt_after|uses_ckpt]
  local name=$1 L=$2 C=$3 kind=$4 exp=$5 LIMIT=$6 STALL=$7 flag=${8:-} O=$WORK/runs/$1
  [ "$flag" = uses_ckpt ] && KEEP_CKPT=1
  [ -f $WORK/STOP ] && { echo "STOP file found"; exit 0; }
  local avail=$(df --output=avail -BG $WORK | tail -1 | tr -dc 0-9)
  [ "$avail" -lt $MIN_FREE_GB ] && { echo "only ${avail} GB free before $name, stopping"; exit 1; }
  CUR=$name; local free=0; while [ $free -lt 60 ]; do [ "$(gpu_busy)" = 0 ] && free=$((free + 10)) || free=0; sleep 10; done
  clean; rm -rf $O; mkdir -p $O
  health || { sleep 300; health || { echo "GPUs unhealthy before $name, stopping"; exit 1; }; }
  if grep -q "__CKPT__" $WORK/configs/$C.yaml; then
    local ck=$(ls -td $WORK/rw/checkpoints/*/*/checkpoint-${CKPT_STEP:-1} 2>/dev/null | head -1)
    [ -n "$ck" ] && sed -i "s#__CKPT__#$ck#" $WORK/configs/$C.yaml
  fi
  local t0=$(date +%s)
  "${ENVV[@]}" SUITE_MARKER=$name bash -c "ray start --head --port $RAY_PORT --num-gpus 2 ${RAY_OBJ_BYTES:+--object-store-memory $RAY_OBJ_BYTES} \
    --include-dashboard=false --disable-usage-stats --temp-dir $RAY_TMP >/dev/null 2>&1"
  echo "ROLL $(git -C $ROLL_DIR rev-parse --short HEAD) dirty=[$(git -C $ROLL_DIR status --porcelain | grep -v '^??' | tr '\n' ' ')] suite=$SUITE_NAME config=$C" > $O/meta.txt
  ( cd $ROLL_DIR && exec setsid "${ENVV[@]}" SUITE_MARKER=$name python examples/$L --config_path $CREL --config_name $C ) > $O/run.log 2>&1 &
  local PID=$! last=0 same=0 reason=exited rc=NA peak_low=999
  while kill -0 $PID 2>/dev/null; do
    sleep 5; local sz=$(stat -c %s $O/run.log)
    [ "$sz" = "$last" ] && same=$((same + 5)) || { same=0; last=$sz; }
    [ "$(faults_since $t0)" != none ] && { reason="GPU fault"; break; }
    local ram=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); [ $ram -gt ${peak_low:-999} ] || peak_low=$ram
    [ $ram -lt $MIN_RAM_GB ] && { reason="host RAM available ${ram} GB < ${MIN_RAM_GB} GB"; break; }
    [ $same -ge $STALL ] && { reason="stalled ${same}s"; break; }
    [ $(( $(date +%s) - t0 )) -ge $LIMIT ] && { reason="time limit"; break; }
  done
  kill -0 $PID 2>/dev/null || { wait $PID; rc=$?; }
  local secs=$(( $(date +%s) - t0 ))
  kill_ours $name
  local err=$(grep -E "^[A-Za-z.]*(Error|Exception): |RayTaskError" $O/run.log | sed 's/\x1b\[[0-9;]*m//g' | head -1 | cut -c1-160 | tr '\t' ' ')
  local st=FAIL steps=NA
  if [ $kind = rlvr ]; then
    local m=$(python3 $ROOT/rlvr_metrics.py $O/run.log 2>/dev/null)
    steps=$(echo "$m" | sed -n 's/steps completed: //p'); steps=${steps:-0}
    local skipped=$(echo "$m" | sed -n 's/steps skipped by ROLL.*: //p')
    grep -q "pipeline complete" $O/run.log && [ "$rc" = 0 ] && [ "$steps" -ge "$exp" ] && st=PASS
    [ $st = PASS ] && [ "${skipped:-0}" -gt 0 ] && st="PASS($skipped step skipped by ROLL: all responses masked)"
  else
    [ "$rc" = 0 ] && [ -z "$err" ] && st=PASS
  fi
  [ $st = FAIL ] && [ "$reason" != exited ] && st="FAIL($reason)"
  local place=$(sed 's/\x1b\[[0-9;]*m//g' $O/run.log | grep -oE "\[[A-Za-z_-]+-[0-9]+-G[0-9]+ [0-9]+ / [0-9]+\]\[PID [0-9]+\] XPU placement: .*current_device=[0-9]+" \
    | sed -E 's/^\[([A-Za-z_-]+-[0-9]+-G[0-9]+) .*current_device=([0-9]+)/\1:xpu\2/' | sort -u | tr '\n' ' ')
  echo "lowest host RAM available during the run: ${peak_low} GB" >> $O/meta.txt
  summarize $O "$st" "$reason"; gzip -f $O/run.log
  sleep 30; local f=$(faults_since $t0); [ "$f" != none ] && sleep 600
  local h; health && h=OK || { sleep 300; health && h=OK || h=FAILED; }
  [ "$flag" = keep_ckpt_after ] && KEEP_CKPT=1 || KEEP_CKPT=""
  clean; KEEP_CKPT=""
  printf "%s\t%s\t%s\t%s\t%s/%s\t%s\t%s\t%s\t%s\t%s\n" "$(date '+%m-%d %H:%M')" $name "$st" $rc $steps $exp $secs "$f" $h "$place" "$err" | tee -a $RES
  CUR=""
  [ $h = FAILED ] && { echo "GPUs unhealthy after $name, stopping"; exit 1; }
}

for p in $(/usr/bin/grep -l "SUITE_MARKER=" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3); do
  echo "$(date +%T) removing leftover from an earlier run: pid $p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-80)"
  kill -TERM $p 2>/dev/null
done
sleep 5; for p in $(/usr/bin/grep -l "SUITE_MARKER=" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3); do kill -9 $p 2>/dev/null; done
clean

while IFS='|' read -r name L C kind exp lim stall flag; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  [ $# -gt 0 ] && ! printf ' %s ' "$@" | grep -q " $name " && continue
  [ -n "${RESUME:-}" ] && [[ "$(awk -F'\t' -v n=$name '$2 == n {r = $3} END {print r}' $RES)" == PASS* ]] && { echo "$name already PASS, skipped"; continue; }
  run_one $name $L $C $kind $exp $lim $stall $flag
done < $SUITE/topology.list
echo "SUITE DONE (latest result per example): $(awk -F'\t' 'NR > 1 {r[$2] = $3} END {for (n in r) print r[n]}' $RES | sed 's/(.*//' | sort | uniq -c | tr '\n' ' ')"
