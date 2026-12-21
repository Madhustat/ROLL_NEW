#!/usr/bin/env bash
# usage: run_moe_lora_nvidia.sh <roll_worktree> <tag> [case ...]   Runs the 2-GPU FSDP2 LoRA cases one at a time.
# Needs WORK with $WORK/rw/models from prepare.sh, and the venv's python first on PATH.
# Writes $WORK/lora_out_<tag>/<case>.log, .rc and .summary.txt, and prints one line per case.
set -u; R=$1; TAG=$2; shift 2; K=$(cd "$(dirname "$0")" && pwd); O=$WORK/lora_out_$TAG; mkdir -p $O
CASES=${*:-L2_all_linear L10_moe_attn L11_moe_all_linear}
mkdir -p $R/examples/moe_lora_2gpu && cp $K/configs/*.yaml $R/examples/moe_lora_2gpu/
[ -e $R/examples/config ] || { echo "missing $R/examples/config"; exit 1; }
echo "ROLL $(git -C $R log --oneline -1) | transformers $(python -c 'import transformers; print(transformers.__version__)' 2>&1 | tail -1) | peft $(python -c 'import peft; print(peft.__version__)' 2>&1 | tail -1) | vllm $(python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1) | torch $(python -c 'import torch; print(torch.__version__)' 2>&1 | tail -1)" > $O/meta.txt
for c in $CASES; do
  rm -rf $WORK/rw/output $WORK/rw/checkpoints $WORK/rw/tensorboard
  ( cd $R && ROLL_WORK=$WORK/rw ROLL_REPO=$R PYTHONPATH=$R timeout ${CASE_TIMEOUT:-2400} python examples/start_rlvr_pipeline.py --config_path moe_lora_2gpu --config_name $c ) > $O/$c.log 2>&1
  echo "rc=$?" > $O/$c.rc
  python $K/rlvr_metrics.py $O/$c.log > $O/$c.summary.txt 2>&1
  lora=$(sed 's/\x1b\[[0-9;]*m//g' $O/$c.log | grep -oE "gather_fsdp2_lora_weights\(adapter_name=[A-Za-z0-9_]+\): num_params=[0-9]+" | sed 's/.*num_params=//' | sort -n | uniq -c | awk '{printf "%s tensors x %s steps; ", $2, $1}')
  err=$(sed 's/\x1b\[[0-9;]*m//g' $O/$c.log | grep -E "^[A-Za-z.]*(Error|Exception): |RayTaskError" | head -1 | cut -c1-200)
  echo "$TAG $c $(cat $O/$c.rc) | steps: $(sed -n 's/steps completed: //p' $O/$c.summary.txt) | complete lines: $(grep -c 'pipeline complete' $O/$c.log) | LoRA synced: ${lora:-none} | first error: ${err:-none}"
done
rm -rf $WORK/rw/output $WORK/rw/checkpoints $WORK/rw/tensorboard
