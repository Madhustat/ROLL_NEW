# CPU check of ROLL's mock vision forward: force_vit_image=True with no pixel_values, as FSDP2 does for a batch with videos and no images.
# usage: python mock_visual_cpu.py <models_dir>
import sys, torch
from transformers import AutoConfig, AutoModelForImageTextToText
from roll.models.model_providers import patch_model
for name in ["Qwen2-VL-2B-Instruct", "Qwen2.5-VL-3B-Instruct", "Qwen3-VL-2B-Instruct"]:
    path = f"{sys.argv[1]}/{name}"
    try:
        cfg = AutoConfig.from_pretrained(path)
        m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16)
        patch_model(m, cfg, use_mcore=False)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        out = m(input_ids=ids, attention_mask=torch.ones_like(ids), force_vit_image=True)
        out.logits.float().sum().backward()
        g = [p.grad for p in m.model.visual.parameters() if p.requires_grad]
        print(f"{name}: OK, vision params with grad {sum(x is not None for x in g)}/{len(g)}")
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {str(e)[:160]}")
    finally:
        m = None
