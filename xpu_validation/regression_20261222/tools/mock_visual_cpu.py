# CPU check of ROLL's mock vision forward (force_vit_image with no pixel_values, as for a video-only batch) on 8-layer Qwen-VL models.
import os, sys, torch
from transformers import AutoConfig, AutoModelForImageTextToText
from roll.models.model_providers import patch_model
for name in ["Qwen2-VL-2B-Instruct-8l", "Qwen2.5-VL-3B-Instruct-8l", "Qwen3-VL-2B-Instruct-8l"]:
    path = os.path.join(os.environ.get("MODELS_DIR", "/madhu_Roll/vl_check_20261216/models"), name)
    try:
        cfg = AutoConfig.from_pretrained(path)
        m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32)
        patch_model(m, cfg, use_mcore=False)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        out = m(input_ids=ids, attention_mask=torch.ones_like(ids), force_vit_image=True)
        out.logits.float().sum().backward()
        vis = m.model.visual
        g = [p.grad for p in vis.parameters() if p.requires_grad]
        print(f"{name}: OK logits {tuple(out.logits.shape)} vision params with grad {sum(x is not None for x in g)}/{len(g)}")
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {str(e)[:160]}")
