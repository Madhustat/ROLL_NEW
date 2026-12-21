#!/usr/bin/env bash
# usage: prepare.sh   (needs WORK; run with the venv's python and hf first on PATH). Puts the two models the LoRA cases
# use into $WORK/rw/models: Qwen2.5-0.5B-Instruct, and a random-weight MoE model with the public Qwen3-30B-A3B layout
# cut to 2 layers and 8 experts (only the public config and tokenizer are downloaded, no weights).
set -eu; K=$(cd "$(dirname "$0")" && pwd); M=$WORK/rw/models; mkdir -p $M
[ -d $M/Qwen2.5-0.5B-Instruct ] || hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir $M/Qwen2.5-0.5B-Instruct
[ -f $WORK/moe_public_cfg/config.json ] || hf download Qwen/Qwen3-30B-A3B --exclude "*.safetensors" --local-dir $WORK/moe_public_cfg
[ -f $M/Qwen3-30B-A3B-shrunk-2l-8e/model.safetensors ] || python $K/build_shrunk_moe.py $WORK/moe_public_cfg $M/Qwen3-30B-A3B-shrunk-2l-8e 2
ls -la $M $M/Qwen3-30B-A3B-shrunk-2l-8e
