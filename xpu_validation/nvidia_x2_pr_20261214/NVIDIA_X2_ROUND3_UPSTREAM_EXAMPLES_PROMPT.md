# Task: NVIDIA round 3 for the X2 PR - every related upstream example, plus the repo's own tests

Rounds 1 and 2 ran 3 kit configs. This round runs **every upstream ROLL example that reaches the changed code**, and
the repo's tests for that code. Each run compares `main` with the PR. Nothing is fixed or tuned: report what happens.

## The change (unchanged since round 2)
- PR head `49202c1` (`Madhustat/ROLL_NEW` `refile/vllm-omni-031-xpu`); base: upstream `main` `344f083`.
- The changed files are loaded only when a config uses `strategy_name: vllm_omni`, which only Qwen-Image does, and by
  the GenEval reward worker. No other ROLL pipeline imports them: the strategy factory and router import them lazily,
  behind `strategy_name == "vllm_omni"`.

## Models that go through the changed code
| Model | Role | How it reaches the changed code |
|---|---|---|
| Qwen-Image | generator (vLLM-Omni) and trained model (FSDP2) | `vllm_omni_strategy.py`, `third_party/vllm_omni/*`, both Qwen-Image adapters |
| Qwen3-VL-8B-Instruct | OCR judge (plain vLLM) | not changed; it runs in the same pipelines |
| GenEval detector + CLIP | GenEval reward | `geneval_scorer.py` (crop box) |

Use the shrunk models from rounds 1 and 2 (`$WORK/models_dl/Qwen-Image-shrunk-2l` and `Qwen3-VL-8B-shrunk-2l`, with the
bf16 `dtype` fix). Do not rebuild them.

## Hard rules
The same as rounds 1 and 2:
- do not edit ROLL source, do not push, and do not open issues or PRs;
- check that 2 GPUs are free before each run;
- never stop other users' processes, and never run `ray stop` machine-wide;
- for every failure, record the first error and traceback, and do not fix it.

## Setup
```bash
cd $WORK && git -C ROLL fetch origin
git -C ROLL checkout -B validation/nvidia-x2-pr-20261214 origin/validation/nvidia-x2-pr-20261214
KIT=$WORK/ROLL/xpu_validation/nvidia_x2_pr_20261214
# reuse $WORK/base (344f083) and $WORK/pr2 (49202c1) from rounds 1 and 2
git -C $WORK/base log --oneline -1; git -C $WORK/pr2 log --oneline -1
```

## Part 1: upstream examples, 2-GPU versions
`make_reduced_examples.py` writes a 2-GPU version of each upstream example into `<worktree>/examples/x2_upstream_2gpu/`.
It changes only size, paths, devices and the tracker, and keeps every other upstream setting. It prints every key it
changes (saved as `reduced_configs.txt`). `run_x2_examples.sh` generates the configs and runs them.

| Case | Upstream example |
|---|---|
| `qi_flow_grpo` | `examples/qwen-image-diffusion/flow_grpo_fsdp2_80GB.yaml` |
| `qi_flow_grpo_2nodes` | `examples/qwen-image-diffusion/flow_grpo_fsdp2_80GB_2nodes.yaml` (single node, 2 GPUs) |
| `qi_diff_nft` | `examples/qwen-image-diffusion/diff_nft_fsdp2_80GB.yaml` (no `transfer_backend` set; ROLL's default) |
| `qi_rollout` | `examples/qwen-image-diffusion/qwen_image_rollout.yaml` |
| `cicd_flow_grpo` | `examples/cicd_pipelines/flow_grpo_qwen_image.yaml` |
| `cicd_diff_nft` | `examples/cicd_pipelines/diff_nft_qwen_image.yaml` (`transfer_backend: TransferQueue` set explicitly) |
| `qi_flow_grpo_geneval` (optional) | `examples/qwen-image-diffusion/flow_grpo_geneval_fsdp2_80GB.yaml` |

```bash
export RAY_TMPDIR=/tmp/rx2_$USER
# venv A (vLLM-Omni 0.18) - required
bash $KIT/run_x2_examples.sh $WORK/base A3_base
bash $KIT/run_x2_examples.sh $WORK/pr2  A3_pr
# venv B (vLLM-Omni 0.31)
bash $KIT/run_x2_examples.sh $WORK/base B3_base
bash $KIT/run_x2_examples.sh $WORK/pr2  B3_pr
```

**GenEval (optional).** It needs `mmdet`, `mmcv`, `open_clip_torch` and `clip_benchmark` to import, and the detector and
CLIP assets in `$WORK/models_dl/geneval_assets`: the `mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.pth` checkpoint,
the `mmdetection` configs, and `vit_large_patch14_clip_224.openai`. The upstream example comment lists the same assets.
If they are available, add `RUN_GENEVAL=1` before the commands above. Otherwise, report GenEval as not run.

**Pass rule (Part 1):**
- **venv A, every case:**
  - `A3_pr` has the same `rc` as `A3_base`;
  - the counts (`sleep`, `weights_reload`, `add_lora`, `lora_pool`) are identical;
  - `cumem_assert` and `add_lora_failed` are 0;
  - the metric differences are within the round-1 noise (DiffNFT `nft_loss` ≤ 0.1514).
- **venv B:**
  - `B3_pr` passes every case with the same kinds of counts as venv A;
  - `B3_base` is expected to fail at engine start, as in round 1.
- Only the 2 known teardown tracebacks may appear (`resource_tracker.py` `KeyError` after `ray.shutdown`).
- `qi_flow_grpo_2nodes` becomes identical to `qi_flow_grpo` on 2 GPUs. Run it anyway, as the upstream file.

**XPU reference** (two Intel XPUs, vLLM-Omni 0.31, the PR):
- the generated `cicd_flow_grpo`, `cicd_diff_nft`, `qi_rollout` and `qi_flow_grpo_geneval` configs match the configs
  that passed in rounds 1 and 2, apart from paths;
- `qi_diff_nft` passed: 3/3 steps, `lora_pool 2`, `num_modules=24`, `cumem_assert 0`, `traceback 0`. Its log shows
  that ROLL's default transfer backend is TransferQueue as well.

## Part 2: the repo's own tests for this code, base vs PR
These are the 9 test files in `tests/diffusion/flow_grpo/`. 7 tests need a CUDA GPU, and several read fixed model
paths. Point those paths at the shrunk models with symlinks (no ROLL edit):
```bash
mkdir -p /tmp/models/Qwen && ln -sfn $WORK/models_dl/Qwen-Image-shrunk-2l /tmp/models/Qwen/Qwen-Image
ln -sfn $WORK/models_dl/Qwen3-VL-8B-shrunk-2l /tmp/models/Qwen/Qwen3-VL-8B-Instruct
export VLLM_OMNI_TEST_MODEL_PATH=$WORK/models_dl/Qwen-Image-shrunk-2l
# test_vllm_omni.py uses /mnt/vdb/lrq/models/Qwen/Qwen-Image; create that link only if you may write there
```
Run each file separately, on each side, in venv A and then venv B:
```bash
for side in base pr2; do for f in $WORK/$side/tests/diffusion/flow_grpo/test_*.py; do
  (cd $WORK/$side && PYTHONPATH=$WORK/$side timeout 1200 python -m pytest -q -p no:cacheprovider -rA $f) \
    >> $WORK/x2_tests_<A|B>_$side.txt 2>&1; done; done
```
**Pass rule (Part 2):**
- the per-test results (`PASSED`, `FAILED`, `ERROR`, `SKIPPED`) are identical for `base` and `pr2` in each venv;
- tests that fail on both sides are existing upstream failures. List them, but they do not fail the PR.

Reference, measured on XPU without GPU tests and with vLLM-Omni 0.31: base and PR both give 5 passed, 8 failed,
2 errors and 7 skipped, with identical per-test results. The 8 failures include
`test_flowgrpo_train_pipeline.py` (`NameError: compute_policy_loss_flow_grpo`) and `test_vllm_omni.py::test_vllm_omni_version_gate`.

## Report (one markdown file)
1. The `git log -1` lines of `base` and `pr2`, and the generated `reduced_configs.txt` for one side.
2. Part 1 table: case | A3_base | A3_pr | verdict, and case | B3_base | B3_pr | verdict. Include `rc`, step metrics and
   counts.
3. Part 2 table: test | A base | A pr | B base | B pr. List the tests that differ first; if none differ, say so.
4. Anything unexpected, quoted from the logs.
