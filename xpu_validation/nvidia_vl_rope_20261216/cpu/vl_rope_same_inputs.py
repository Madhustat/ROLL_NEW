# CPU-only: feed the SAME encoded inputs (saved from one processor run) to ROLL's Qwen-VL position-id provider.
# usage: python vl_rope_same_inputs.py <model_dir> <inputs.pt> <out.pt>   (inputs.pt is created on first use)
import os, sys, torch, transformers
from roll.models.model_providers import get_extra_data_provider, default_processor_provider
from roll.configs.model_args import ModelArguments
M, INP, OUT = sys.argv[1:4]
proc = default_processor_provider(ModelArguments(model_name_or_path=M))
if not os.path.exists(INP):
    import numpy as np
    from PIL import Image
    proc.tokenizer.padding_side = "left"
    chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], add_generation_prompt=True)
    kw = {"video": dict(text=[chat([{"type": "video"}, {"type": "text", "text": "What happens?"}])],
                        videos=[[np.full((224, 224, 3), i * 30, dtype=np.uint8) for i in range(4)]]),
          "image_and_text": dict(text=[chat([{"type": "image"}, {"type": "text", "text": "Describe."}])], images=[Image.new("RGB", (224, 224), "white")])}
    enc = {}
    for n, k in kw.items():
        e = proc(**k, padding=True, return_tensors="pt")
        enc[n] = {k2: e[k2] for k2 in ("input_ids", "attention_mask", "image_grid_thw", "video_grid_thw", "second_per_grid_ts") if k2 in e}
    torch.save({"transformers": transformers.__version__, "enc": enc}, INP); print("saved inputs from transformers", transformers.__version__)
d = torch.load(INP); prov = get_extra_data_provider(M, processor=proc); res = {"transformers": transformers.__version__}
for n, args in d["enc"].items():
    try:
        res[n] = prov(**args)["position_ids"]; print(f"{n}: OK {tuple(res[n].shape)} (inputs from {d['transformers']})")
    except Exception as e:
        print(f"{n}: FAIL {type(e).__name__}: {str(e)[:120]}")
torch.save(res, OUT)
