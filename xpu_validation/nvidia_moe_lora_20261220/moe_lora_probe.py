"""CPU check: which layers of an MoE model get LoRA adapters through ROLL's own setup_lora_training.

Usage: moe_lora_probe.py <model_dir> (a folder with only config.json also works). Runs each LoRA target list on a fresh copy of the model and prints, per target
list: number of LoRA tensors, the layer names that received adapters, and how many sit in attention vs in the experts.
"""
import os
import sys
from collections import Counter

if os.environ.get("PROBE_NO_KERNELS"):
    # transformers 5.2.0 cannot import this venv's newer `kernels` (flash-attention hub kernels); not used by this check.
    sys.modules["kernels"] = None

import peft
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

from roll.configs import ModelArguments
from roll.models.model_providers import setup_lora_training

model_dir = sys.argv[1]
print(f"transformers {transformers.__version__} | peft {peft.__version__} | torch {torch.__version__}")

def load():
    # A folder with only config.json gives a randomly initialised model: enough here, adapters depend on the layout only.
    if not any(f.endswith((".safetensors", ".bin")) for f in os.listdir(model_dir)):
        return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_dir))
    return AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)


base = load()
block = base.model.layers[0].mlp
print(f"layer 0 mlp class: {type(block).__name__}")
print("layer 0 mlp sub-modules:", [(n, type(m).__name__) for n, m in block.named_modules() if n])
print("layer 0 mlp parameters:", [(n, tuple(p.shape)) for n, p in block.named_parameters()])
del base

TARGETS = {
    "attention only": "o_proj,q_proj,k_proj,v_proj",
    "attention + expert names": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    "expert names only": "gate_proj,up_proj,down_proj",
}
for label, target in TARGETS.items():
    model = load()
    args = ModelArguments(model_name_or_path=model_dir, lora_target=target, lora_rank=32, lora_alpha=32)
    try:
        model = setup_lora_training(None, model, args, is_trainable=True)
    except Exception as e:
        print(f"[{label}] target={target}: {type(e).__name__}: {str(e)[:200]}")
        continue
    lora = [n for n, _ in model.named_parameters() if ".lora_A." in n or ".lora_B." in n]
    leaf = Counter(n.split(".lora_")[0].split(".")[-1] for n in lora)
    in_attn = sum(".self_attn." in n for n in lora)
    in_mlp = sum(".mlp." in n for n in lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{label}] target={target}: LoRA tensors={len(lora)} (attention={in_attn}, mlp/experts={in_mlp}) "
          f"by layer name={dict(sorted(leaf.items()))} trainable params={trainable}")
    del model
