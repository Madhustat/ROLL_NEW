#!/usr/bin/env bash
# usage: run_vl_nvidia.sh <roll_worktree> <tag> [case ...]   Runs the 2-GPU VL cases on one side (base or pr).
# Needs WORK (scratch dir) with $WORK/rw/models and $WORK/rw/data laid out as in the prompt.
set -u; R=$1; TAG=$2; shift 2; K=$(cd "$(dirname "$0")" && pwd); O=$WORK/vl_out_$TAG; mkdir -p $O
CASES=${*:-VL_3b_math}
mkdir -p $R/examples/vl_2gpu && cp $K/configs/*.yaml $R/examples/vl_2gpu/
[ -e $R/examples/config ] || { echo "missing $R/examples/config"; exit 1; }
echo "ROLL $(git -C $R log --oneline -1) | transformers $(python -c 'import transformers; print(transformers.__version__)' 2>&1 | tail -1) | vllm $(python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1) | torch $(python -c 'import torch; print(torch.__version__)' 2>&1 | tail -1)" > $O/meta.txt
for c in $CASES; do
  case $c in
    VL_rollout) launcher=start_rlvr_vl_rollout_pipeline.py; cfg=VL_3b_math ;;
    VL_sokoban_lora|VL_geo3k_qwen3vl) launcher=start_agentic_pipeline.py; cfg=$c ;;
    VL_distill) launcher=start_distill_vl_pipeline.py; cfg=$c ;;
    *) launcher=start_rlvr_vl_pipeline.py; cfg=$c ;;
  esac
  rm -rf $WORK/rw/output $WORK/rw/checkpoints $R/output
  ( cd $R && ROLL_WORK=$WORK/rw PYTHONPATH=$R timeout ${CASE_TIMEOUT:-3600} python examples/$launcher --config_path vl_2gpu --config_name $cfg ) > $O/$c.log 2>&1
  echo "rc=$?" > $O/$c.rc
  python $K/rlvr_metrics.py $O/$c.log > $O/$c.summary.txt 2>&1
  err=$(sed 's/\x1b\[[0-9;]*m//g' $O/$c.log | grep -E "^[A-Za-z.]*(Error|Exception): |RayTaskError" | head -1 | cut -c1-200)
  echo "$TAG $c $(cat $O/$c.rc) | steps: $(sed -n 's/steps completed: //p' $O/$c.summary.txt) | complete lines: $(grep -c 'pipeline complete' $O/$c.log) | first error: ${err:-none}"
done
rm -rf $WORK/rw/output $WORK/rw/checkpoints $R/output
