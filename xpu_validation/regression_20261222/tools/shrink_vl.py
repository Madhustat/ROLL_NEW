# Keep the first N language-model layers of a Qwen VL checkpoint (real weights, full vision tower); for memory-limited code-path checks.
# usage: python shrink_vl.py <src_dir> <dst_dir> <n_layers>
import json, os, re, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if not f.endswith(".safetensors") and f != "model.safetensors.index.json" and os.path.isfile(os.path.join(src, f)):
        shutil.copy(os.path.join(src, f), dst)
cfg = json.load(open(f"{src}/config.json"))
tgt = cfg["text_config"] if "num_hidden_layers" in cfg.get("text_config", {}) else cfg
old = tgt["num_hidden_layers"]; tgt["num_hidden_layers"] = n
if "layer_types" in tgt: tgt["layer_types"] = tgt["layer_types"][:n]
if "max_window_layers" in tgt: tgt["max_window_layers"] = min(tgt["max_window_layers"], n)
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=2)
pat = re.compile(r"(?:^|\.)(?:language_model\.)?(?:model\.)?layers\.(\d+)\.")
out = {}
for f in sorted(x for x in os.listdir(src) if x.endswith(".safetensors")):
    with safe_open(os.path.join(src, f), "pt") as r:
        for k in r.keys():
            m = pat.search(k)
            if m and "visual" not in k and int(m.group(1)) >= n:
                continue
            out[k] = r.get_tensor(k)
save_file(out, f"{dst}/model.safetensors", metadata={"format": "pt"})
print(f"{os.path.basename(src)}: layers {old} -> {n}, tensors {len(out)}, GB {sum(t.numel() * t.element_size() for t in out.values()) / 1e9:.2f}")
