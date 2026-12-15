"""Summarize one Qwen-Image run.log: per-step metrics plus the sleep/wake and LoRA evidence lines."""
import ast
import re
import sys

KEYS = ("reward/ocr/score/mean", "actor/pg_loss@sum", "actor/nft_loss@sum", "actor_train/grad_norm",
        "system/max_memory_allocated@max")
COUNTS = {
    "sleep": r"CustomAsyncOmni sleep: level=",
    "weights_reload": r"CustomAsyncOmni process_weights_after_loading:",
    "add_lora": r"CustomAsyncOmni add_lora:",
    "lora_pool": r"op=add_lora_in_weights_pool",
    "cumem_assert": r"cumem allocator is not available",
    "add_lora_failed": r"custom_add_lora.*(fail|error)|(fail|error).*custom_add_lora",
    "traceback": r"Traceback \(most recent call last\)",
    "ocr_score_lines": r"\"score\": [0-9.]+",
}
text = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
text = re.sub(r"np\.(?:float|int)\d*\(([^()]*)\)", r"\1", text)  # numpy 2 prints np.float64(x)
for line in text.splitlines():
    m = re.search(r"DiffusionPipeline train metrics step=(\d+) metrics=(\{.*\})", line)
    if m:
        d = ast.literal_eval(m.group(2))
        print("step", m.group(1), {k: round(d[k], 6) for k in KEYS if k in d})
for name, pat in COUNTS.items():
    print(f"{name}: {len(re.findall(pat, text, flags=re.I))}")
scores = [float(s) for s in re.findall(r"\"score\": ([0-9.]+)", text)]
print("ocr scores:", scores[:16])
