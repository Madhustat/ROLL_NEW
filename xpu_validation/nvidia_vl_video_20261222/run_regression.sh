#!/usr/bin/env bash
# usage: run_regression.sh <roll_worktree> <tag> <case> [case ...]   Runs 2-GPU cases one at a time on one tree.
# Needs WORK with $WORK/rw/models and $WORK/rw/data from prepare_data.sh, and the venv's python first on PATH.
# Writes $WORK/reg_out_<tag>/<case>.log, .rc and .summary.txt and prints one line per case. O_resume must follow O_save.
set -u; R=$1; TAG=$2; shift 2; K=$(cd "$(dirname "$0")" && pwd); O=$WORK/reg_out_$TAG; mkdir -p $O
mkdir -p $R/examples/reg_2gpu && cp $K/configs/*.yaml $R/examples/reg_2gpu/
[ -e $R/examples/config ] || { echo "missing $R/examples/config"; exit 1; }
echo "ROLL $(git -C $R log --oneline -1) modified=[$(git -C $R status --porcelain -- roll | tr '\n' ' ')] | transformers $(python -c 'import transformers; print(transformers.__version__)' 2>&1 | tail -1) | vllm $(python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1) | torch $(python -c 'import torch; print(torch.__version__)' 2>&1 | tail -1)" > $O/meta.txt
for c in "$@"; do
  case $c in
    VL_rollout) launcher=start_rlvr_vl_rollout_pipeline.py; cfg=VL_3b_math ;;
    VL_sokoban_lora|VL_geo3k_qwen3vl) launcher=start_agentic_pipeline.py; cfg=$c ;;
    VL_distill) launcher=start_distill_vl_pipeline.py; cfg=$c ;;
    O_save|O_resume) launcher=start_rlvr_pipeline.py; cfg=$c ;;
    *) launcher=start_rlvr_vl_pipeline.py; cfg=$c ;;
  esac
  rm -rf $WORK/rw/output $WORK/rw/tensorboard $R/output
  [ $c = O_resume ] || rm -rf $WORK/rw/checkpoints
  if [ $c = O_resume ]; then
    ck=$(ls -td $WORK/rw/checkpoints/*/*/checkpoint-2 2>/dev/null | head -1)
    [ -n "$ck" ] || { echo "$TAG O_resume: no checkpoint-2 from O_save, skipped"; continue; }
    sed -i "s#__CKPT__#$ck#" $R/examples/reg_2gpu/O_resume.yaml
  fi
  ( cd $R && ROLL_WORK=$WORK/rw ROLL_REPO=$R PYTHONPATH=$R timeout ${CASE_TIMEOUT:-3600} python examples/$launcher --config_path reg_2gpu --config_name $cfg ) > $O/$c.log 2>&1
  echo "rc=$?" > $O/$c.rc
  python $K/rlvr_metrics.py $O/$c.log > $O/$c.summary.txt 2>&1
  err=$(sed 's/\x1b\[[0-9;]*m//g' $O/$c.log | grep -E "^[A-Za-z.]*(Error|Exception): |RayTaskError" | head -1 | cut -c1-200)
  extra=""; [ $c = O_resume ] && extra=" | resumed from: $(sed 's/\x1b\[[0-9;]*m//g' $O/$c.log | grep -oE "checkpoint-[0-9]+" | head -1)"
  echo "$TAG $c $(cat $O/$c.rc) | steps: $(sed -n 's/steps completed: //p' $O/$c.summary.txt) | complete lines: $(grep -c 'pipeline complete' $O/$c.log)$extra | first error: ${err:-none}"
done
cp $K/configs/O_resume.yaml $R/examples/reg_2gpu/O_resume.yaml
rm -rf $WORK/rw/output $WORK/rw/tensorboard $R/output
