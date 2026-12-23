# CPU-only: run ROLL's Qwen-VL position-id provider on fixed inputs and save the results.
# usage: python vl_rope_cases.py <model_dir> <out.pt>
import sys, torch, transformers, numpy as np
from PIL import Image
from roll.models.model_providers import get_extra_data_provider, default_processor_provider
from roll.configs.model_args import ModelArguments
M, OUT = sys.argv[1], sys.argv[2]
proc = default_processor_provider(ModelArguments(model_name_or_path=M))
proc.tokenizer.padding_side = "left"
prov = get_extra_data_provider(M, processor=proc)
def img(w, h, c): return Image.new("RGB", (w, h), c)
def chat(parts): return proc.apply_chat_template([{"role": "user", "content": parts}], add_generation_prompt=True)
cases = {
  "text_only": dict(text=[chat([{"type": "text", "text": "What is 2+2?"}])]),
  "one_image": dict(text=[chat([{"type": "image"}, {"type": "text", "text": "Describe."}])], images=[img(224, 224, "white")]),
  "two_images": dict(text=[chat([{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Compare."}])], images=[img(224, 224, "red"), img(448, 280, "blue")]),
  "batch2_leftpad": dict(text=[chat([{"type": "image"}, {"type": "text", "text": "Short."}]),
                               chat([{"type": "image"}, {"type": "text", "text": "A much longer question about this picture and its colours?"}])],
                         images=[img(224, 224, "green"), img(336, 336, "black")]),
  "video": dict(text=[chat([{"type": "video"}, {"type": "text", "text": "What happens?"}])],
                videos=[[np.full((224, 224, 3), i * 30, dtype=np.uint8) for i in range(4)]]),
}
res = {"transformers": transformers.__version__}
for name, kw in cases.items():
    try:
        enc = proc(**kw, padding=True, return_tensors="pt")
        args = {k: enc[k] for k in ("input_ids", "attention_mask", "image_grid_thw", "video_grid_thw", "second_per_grid_ts") if k in enc}
        out = prov(**args)
        res[name] = {"position_ids": out["position_ids"], "proc_mm": enc.get("mm_token_type_ids"), "input_ids": enc["input_ids"]}
        print(f"{name}: OK position_ids {tuple(out['position_ids'].shape)}")
    except Exception as e:
        res[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"{name}: FAIL {res[name]['error']}")
torch.save(res, OUT)
