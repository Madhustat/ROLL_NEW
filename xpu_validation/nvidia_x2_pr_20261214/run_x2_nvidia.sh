#!/usr/bin/env bash
# usage: run_x2_nvidia.sh <roll_worktree> <tag>   Runs the 3 Qwen-Image cases on one side; output in $WORK/x2_out_<tag>/.
set -u; R=$1; TAG=$2; K=$(cd "$(dirname "$0")" && pwd); O=$WORK/x2_out_$TAG; mkdir -p $O
C=$R/examples/x2_qwen_image_2gpu; mkdir -p $C
for f in $K/configs/*.yaml; do sed -e "s#__KIT__#$K#g" -e "s#__WORK__#$WORK#g" $f > $C/$(basename $f); done
echo "ROLL $(git -C $R log --oneline -1) | vllm $(python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1) | vllm_omni $(python -c 'import vllm_omni; print(vllm_omni.__version__)' 2>&1 | tail -1)" > $O/meta.txt
run() { launcher=$1 cfg=$2
  rm -rf $WORK/output $R/output
  ( cd $R && PYTHONPATH=$R DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA timeout 1500 python examples/$launcher \
      --config_path x2_qwen_image_2gpu --config_name $cfg ) > $O/$cfg.log 2>&1
  echo "rc=$?" > $O/$cfg.rc
  python $K/x2_summary.py $O/$cfg.log > $O/$cfg.summary.txt
  echo "$TAG $cfg $(cat $O/$cfg.rc) | $(grep -E '^(sleep|lora_pool|cumem_assert|add_lora_failed|traceback):' $O/$cfg.summary.txt | tr '\n' ' ')"
}
run start_diffusion_pipeline.py         flow_grpo_qwen_image_2gpu
run start_diffusion_pipeline.py         diff_nft_qwen_image_2gpu
run start_diffusion_rollout_pipeline.py qwen_image_rollout_2gpu
rm -rf $WORK/output $R/output
