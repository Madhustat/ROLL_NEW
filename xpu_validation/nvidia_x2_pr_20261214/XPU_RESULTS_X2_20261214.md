# XPU results for the X2 PR (2026-12-14)

- Two Intel XPUs. torch 2.14.0+xpu, vllm 0.31.0+xpu, vllm-omni 0.31.0rc1, diffusers 0.43.0, transformers 5.17.0,
  peft 0.18.1, Pillow 13.0.0, ray 2.48.0, Python 3.12.3.
- Code: PR commit `ab08333` merged with the other open XPU PRs (the XPU platform support is needed on XPU).
  The no-fix control is the same merge without `ab08333`.
- Configs: the ones in `configs/` (named `*_2xpu` on XPU). Models: shrunk 2-layer random-init models from
  `make_shrunk_qwen_image.py`.

| Run | rc | Steps | First error |
|---|---|---|---|
| FlowGRPO, no fix | 1 | 0 | `AttributeError: module 'torch.xpu.memory' has no attribute '_set_allocator_settings'` |
| FlowGRPO, fix | 0 | 2/2 | - |
| DiffNFT, fix | 0 | 3/3 | - |
| Rollout, fix | 0 | 2/2 | - |
| FlowGRPO + GenEval, fix | 0 | 2/2 | - |

DiffNFT LoRA: `Loaded LoRA model: ... num_modules=24` (includes `to_out`).

## x2_summary.py output (fix side)

### x2b_fix_fg
```
step 0 {'reward/ocr/score/mean': 0.0, 'actor/pg_loss@sum': 0.0, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 4.963695}
step 1 {'reward/ocr/score/mean': 0.0, 'actor/pg_loss@sum': 0.0, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 4.962893}
sleep: 6
weights_reload: 4
add_lora: 0
lora_pool: 0
cumem_assert: 0
add_lora_failed: 0
traceback: 0
ocr_score_lines: 24
```

### x2b_fix_nft
```
step 0 {'reward/ocr/score/mean': 0.0, 'actor/nft_loss@sum': 111.783512, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 3.559973}
step 1 {'reward/ocr/score/mean': 0.0, 'actor/nft_loss@sum': 111.680483, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 3.55819}
step 2 {'reward/ocr/score/mean': 0.0, 'actor/nft_loss@sum': 111.603825, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 3.561242}
sleep: 8
weights_reload: 6
add_lora: 12
lora_pool: 2
cumem_assert: 0
add_lora_failed: 0
traceback: 0
ocr_score_lines: 28
```

### x2b_fix_roll
```
sleep: 0
weights_reload: 0
add_lora: 0
lora_pool: 0
cumem_assert: 0
add_lora_failed: 0
traceback: 0
ocr_score_lines: 8
```

### x2b_fix_gen
```
step 0 {'actor/pg_loss@sum': 0.0, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 5.170694}
step 1 {'actor/pg_loss@sum': 0.0, 'actor_train/grad_norm': 0.0, 'system/max_memory_allocated@max': 5.170286}
sleep: 6
weights_reload: 4
add_lora: 0
lora_pool: 0
cumem_assert: 0
add_lora_failed: 0
traceback: 0
ocr_score_lines: 0
```
