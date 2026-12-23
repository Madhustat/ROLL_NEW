#!/usr/bin/env bash
# Run every suite in order in the foreground: core, lora, offload_ckpt, vl (the two video cases are left out; see README.md).
# Work dirs: $REGR_BASE/work_<suite> (default REGR_BASE=$HOME/roll_xpu_regression). Log: $REGR_BASE/run_all.log.
# Stop between suites: touch $REGR_BASE/STOP. Stop after the current case: touch $REGR_BASE/work_<suite>/STOP.
# RESUME=1 skips cases whose latest result is PASS. Every run_suite.sh setting (README.md) is passed through.
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
BASE=${REGR_BASE:-$HOME/roll_xpu_regression}; mkdir -p $BASE
log() { echo "$(date '+%F %T') $*" | tee -a $BASE/run_all.log; }
summary() { awk -F'\t' 'NR > 1 {r[$2] = $3} END {for (n in r) {s = r[n]; sub(/\(.*/, "", s); c[s]++} for (k in c) printf "%s=%d ", k, c[k]}' $1; }
VL_CASES=$(awk -F'|' '!/^#/ && NF > 1 && $1 !~ /^VL_video/ {print $1}' $ROOT/vl/topology.list)
for s in core lora offload_ckpt vl; do
  [ -f $BASE/STOP ] && { log "STOP file, exiting"; exit 0; }
  W=$BASE/work_$s
  log "$s start, ROLL $(git -C $ROOT/../.. rev-parse --short HEAD)"
  if [ $s = vl ]; then SUITE_FG=1 WORK=$W $ROOT/run_suite.sh vl $VL_CASES; else SUITE_FG=1 WORK=$W $ROOT/run_suite.sh $s; fi >> $BASE/run_all.out 2>&1
  log "$s done: $(summary $W/results.tsv)"
done
