# Task: NVIDIA round 4 for the X2 PR - the upstream Qwen-Image examples at 5 training steps

Round 3 ran the 2-GPU upstream examples for 2 steps (DiffNFT 3) and passed. This round runs the **same Part 1 again
with 5 steps for every case**, so each run goes through five generate -> sleep -> train -> weight reload (+ LoRA) ->
wake cycles. Nothing else changes: same code, venvs, shrunk models, GPUs check and hard rules as round 3. Report what
happens; do not fix or tune anything.

## What changed in the kit
- `make_reduced_examples.py` takes `X2_MAX_STEPS`: when set, every case uses that `max_steps`. Unset, it behaves as in
  round 3.
- `run_x2_examples.sh` takes `CASE_TIMEOUT` (seconds per case, default 1500).
- Code under test is unchanged: base `344f083`, PR `49202c1`.

## Setup
```bash
cd $WORK && git -C ROLL fetch origin
git -C ROLL checkout -B validation/nvidia-x2-pr-20261214 origin/validation/nvidia-x2-pr-20261214
KIT=$WORK/ROLL/xpu_validation/nvidia_x2_pr_20261214
git -C $WORK/base log --oneline -1; git -C $WORK/pr2 log --oneline -1   # 344f083 / 49202c1
```

## Run (Part 1 only, 6 cases per side; GenEval optional as before)
```bash
export RAY_TMPDIR=/tmp/rx2_$USER X2_MAX_STEPS=5 CASE_TIMEOUT=2400
# venv A (vLLM-Omni 0.18) - required
bash $KIT/run_x2_examples.sh $WORK/base A4_base
bash $KIT/run_x2_examples.sh $WORK/pr2  A4_pr
# venv B (vLLM-Omni 0.31)
bash $KIT/run_x2_examples.sh $WORK/base B4_base
bash $KIT/run_x2_examples.sh $WORK/pr2  B4_pr
```
Check first that `reduced_configs.txt` shows `max_steps -> 5` for every case.

## Pass rule
- **venv A, every case:** `A4_pr` has the same `rc` as `A4_base`; 5/5 steps on both; the counts (`sleep`,
  `weights_reload`, `add_lora`, `lora_pool`) are identical; `cumem_assert` and `add_lora_failed` are 0; metric
  differences are within the round-1 noise (DiffNFT `nft_loss` <= 0.1514 per step).
- **venv B:** `B4_pr` passes every case with 5/5 steps and the same counts as `A4_pr`; `B4_base` is expected to fail at
  engine start (`ModuleNotFoundError: ... async_omni_diffusion`), as in rounds 1-3.
- **No growth over the 5 steps:** `lora_pool` stays 2 in the DiffNFT cases, and `system/max_memory_allocated@max` does
  not grow from step to step (report the per-step values).
- Only the 2 known teardown tracebacks may appear (`resource_tracker.py` `KeyError` after `ray.shutdown`).

**XPU reference** (two Intel XPUs, vLLM-Omni 0.31, the PR, same 5-step configs): results are added to
`XPU_RESULTS_X2_20261214.md` when the XPU run finishes.

## Report (one markdown file)
1. The `git log -1` lines of `base` and `pr2`, and the `max_steps` lines from `reduced_configs.txt`.
2. Table: case | A4_base | A4_pr | verdict, and case | B4_base | B4_pr | verdict, with `rc`, steps, per-step metrics
   (score, loss, grad_norm, max memory) and counts.
3. Anything unexpected, quoted from the logs.
