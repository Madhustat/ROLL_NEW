# Compare: fix on new transformers vs main on the pinned 5.2.0; also our mm_token_type_ids vs the processor's own.
import sys, torch
a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])  # a = fix @ new tf, b = main @ 5.2.0
print(f"A: fix @ transformers {a['transformers']}   B: main @ transformers {b['transformers']}")
from roll.models.model_providers import get_extra_data_provider  # noqa (path check)
img_id, vid_id = int(sys.argv[3]), int(sys.argv[4])
for k in a:
    if k == "transformers": continue
    ra, rb = a[k], b.get(k, {})
    if "error" in ra or "error" in rb:
        print(f"{k}: A={'ERR '+ra['error'] if 'error' in ra else 'ok'} | B={'ERR '+rb['error'] if 'error' in rb else 'ok'}"); continue
    same = torch.equal(ra["position_ids"], rb["position_ids"])
    mm = "n/a"
    if ra["proc_mm"] is not None:
        ids = ra["input_ids"]; ours = torch.zeros_like(ids); ours[ids == img_id] = 1; ours[ids == vid_id] = 2
        mm = "IDENTICAL" if torch.equal(ours, ra["proc_mm"].to(ours.dtype)) else "DIFFERENT"
    print(f"{k}: position_ids A vs B {'IDENTICAL' if same else 'DIFFERENT'} {tuple(ra['position_ids'].shape)} | our mm_token_type_ids vs processor: {mm}")
