#!/usr/bin/env bash
# usage: run_x2_examples.sh <roll_worktree> <tag> [case ...]   Runs the 2-GPU upstream Qwen-Image examples on one side.
# Cases default to every config written by make_reduced_examples.py except qi_flow_grpo_geneval (set RUN_GENEVAL=1).
set -u; R=$1; TAG=$2; shift 2; K=$(cd "$(dirname "$0")" && pwd); O=$WORK/x2_out_$TAG; mkdir -p $O
python $K/make_reduced_examples.py $R $WORK $K > $O/reduced_configs.txt || { echo "config generation failed"; exit 1; }
CASES=${*:-"qi_flow_grpo qi_flow_grpo_2nodes qi_diff_nft qi_rollout cicd_flow_grpo cicd_diff_nft"}
[ "${RUN_GENEVAL:-0}" = 1 ] && [ -z "$*" ] && CASES="$CASES qi_flow_grpo_geneval"
echo "ROLL $(git -C $R log --oneline -1) | vllm $(python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1) | vllm_omni $(python -c 'import vllm_omni; print(vllm_omni.__version__)' 2>&1 | tail -1)" > $O/meta.txt
for c in $CASES; do
  launcher=start_diffusion_pipeline.py; [ "$c" = qi_rollout ] && launcher=start_diffusion_rollout_pipeline.py
  rm -rf $WORK/output/$c $R/output
  ( cd $R && PYTHONPATH=$R${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH} DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA timeout ${CASE_TIMEOUT:-1500} python examples/$launcher \
      --config_path x2_upstream_2gpu --config_name $c ) > $O/$c.log 2>&1
  echo "rc=$?" > $O/$c.rc
  python $K/x2_summary.py $O/$c.log > $O/$c.summary.txt
  echo "$TAG $c $(cat $O/$c.rc) | $(grep -E '^(sleep|weights_reload|add_lora|lora_pool|cumem_assert|add_lora_failed|traceback):' $O/$c.summary.txt | tr '\n' ' ')"
done
rm -rf $WORK/output $R/output
