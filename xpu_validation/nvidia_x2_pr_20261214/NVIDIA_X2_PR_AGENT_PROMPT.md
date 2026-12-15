# Task: NVIDIA check for one ROLL PR (vLLM-Omni 0.31 support for Qwen-Image, "X2")

You are on an NVIDIA machine with at least 2 free GPUs. Check **one PR** against its base, in up to three
environments, and return one short report (format at the end).

## The change
- PR branch: `Madhustat/ROLL_NEW` `refile/vllm-omni-031-xpu`, head `ab08333`.
- Base: upstream `alibaba/ROLL` `main` at `344f083`. The PR is a single commit on it.
- 7 files change, all on the vLLM-Omni (Qwen-Image) path:
  - `roll/third_party/vllm_omni/__init__.py`, `async_omni.py`, `worker.py`
  - `roll/distributed/strategy/vllm_omni_strategy.py`
  - `roll/pipeline/diffusion/models/qwen_image/qwen_image_adapter.py`, `vllm_omni_qwen_image_adapter.py`
  - `roll/pipeline/diffusion/rewards/geneval_scorer.py`
- What the PR claims:
  1. With vLLM-Omni 0.18 (the version in `requirements_omni.txt`), nothing changes on CUDA. Every 0.31-only path is
     off: feature checks (`hasattr`, dataclass fields, function signature) or a `vllm_omni >= 0.31` check. The sleep
     allocator is still `CuMemAllocator`.
  2. With vLLM-Omni 0.31, Qwen-Image flow_grpo, diff_nft (LoRA) and rollout work. On `main`, 0.31 is expected to fail
     or hang (from code: list prompts are rejected, `DiffusionOutput` has no `custom_output`, the worker has no
     `load_weights`, generate() waits on the frontend sleep state).
  3. On CUDA, the allocator chosen by vLLM's factory is `CuMemAllocator`, the same as before.
- **Your main question (Part A): with vLLM-Omni 0.18, does this PR change anything on NVIDIA?** Expected answer: no.

## Hard rules
- Do not edit any ROLL source file. Do not push anything, and do not open issues or PRs.
- Within one part, both sides use the same venv and GPUs. Only the worktree changes (`base` vs `pr`).
- Before each run, check with `nvidia-smi` that 2 GPUs are free, then export `CUDA_VISIBLE_DEVICES` with them.
  Use a short private `RAY_TMPDIR`. Never stop other users' processes, and never run `ray stop` machine-wide.
- If something fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix
  it.

## 1. Setup
```bash
export WORK=<disk with >= 150 GB free>/nv_x2_pr && mkdir -p $WORK && cd $WORK
git clone -b validation/nvidia-x2-pr-20261214 https://github.com/Madhustat/ROLL_NEW.git ROLL
git -C ROLL fetch https://github.com/alibaba/ROLL.git main
git -C ROLL worktree add $WORK/base 344f083
git -C ROLL worktree add $WORK/pr   ab08333
git -C ROLL diff --stat 344f083 ab08333   # must be: 7 files changed, 116 insertions(+), 18 deletions(-)
KIT=$WORK/ROLL/xpu_validation/nvidia_x2_pr_20261214
```
If the clone fails on Git LFS, set `GIT_LFS_SKIP_SMUDGE=1`.

**Models.** The configs use shrunk random-init models: 2 transformer layers, real VAE, tokenizer and scheduler.
```bash
hf download Qwen/Qwen-Image               --local-dir $WORK/models_dl/Qwen-Image
hf download Qwen/Qwen3-VL-8B-Instruct     --local-dir $WORK/models_dl/Qwen3-VL-8B-Instruct
python $KIT/make_shrunk_qwen_image.py --src_image $WORK/models_dl/Qwen-Image --src_judge $WORK/models_dl/Qwen3-VL-8B-Instruct \
  --dst_image $WORK/models_dl/Qwen-Image-shrunk-2l --dst_judge $WORK/models_dl/Qwen3-VL-8B-shrunk-2l --layers 2
```
Build the shrunk models once, and use the same files for every run.

**Runs.** `bash $KIT/run_x2_nvidia.sh <worktree> <tag>` runs 3 cases on one side:
- `flow_grpo_qwen_image_2gpu`: FlowGRPO, 2 steps.
- `diff_nft_qwen_image_2gpu`: DiffNFT with LoRA rank 64, 2 steps.
- `qwen_image_rollout_2gpu`: rollout only.

It copies the configs into `<worktree>/examples/x2_qwen_image_2gpu/`. These are configs, not code. For each case it
writes `$WORK/x2_out_<tag>/<case>.log`, `.rc` and `.summary.txt`. `x2_summary.py` prints per-step metrics and counts
of these lines:

| Count | What it is |
|---|---|
| `sleep` | `CustomAsyncOmni sleep:` |
| `weights_reload` | `process_weights_after_loading:` |
| `add_lora` | `CustomAsyncOmni add_lora:` |
| `lora_pool` | `op=add_lora_in_weights_pool`: the LoRA buffers were allocated in the sleep allocator's pool |
| `cumem_assert` | `cumem allocator is not available` |
| `add_lora_failed` | `custom_add_lora` failures |
| `traceback` | Python tracebacks |

The random judge scores every image 0, so `grad_norm` is 0 in flow_grpo. This is expected, and it is the same on XPU.

## 2. Part A (required): vLLM-Omni 0.18, base vs pr
- **venv A:** torch CUDA, `pip install vllm==0.18.0 vllm-omni==0.18.0` (the vLLM-Omni docs pair 0.18 with vLLM 0.18.0;
  the `# vllm==0.17.1` comment in `requirements_omni.txt` is older). Then install the rest of `requirements_omni.txt`,
  except `vllm_omni`, `TransferQueue==...+no.limit...` and `ml_tracker` (the tracker in these configs is
  tensorboard). If vLLM 0.18.0 cannot be installed, use 0.17.1 and record it.
- Run:
  ```bash
  export RAY_TMPDIR=/tmp/rx2_$USER
  bash $KIT/run_x2_nvidia.sh $WORK/base A_base
  bash $KIT/run_x2_nvidia.sh $WORK/pr   A_pr
  ```
- **Pass rule (A):**
  - Every case has `rc=0` on both sides.
  - The per-step metric lines are identical. If they are not identical, report the max abs difference per key, and
    run `base` twice to show the run-to-run noise.
  - The counts (`sleep`, `weights_reload`, `add_lora`, `lora_pool`) are equal on both sides.
  - `cumem_assert`, `add_lora_failed` and `traceback` are 0 on both sides.
  - If `base` itself fails in venv A, report it. That is a pre-existing problem and not a result for the PR. Still
    run `pr` and compare the first error.

## 3. Part B: vLLM-Omni 0.31 + vLLM 0.31, base vs pr
- **venv B:** torch CUDA, `vllm==0.31.0` (any 0.31.x), `vllm-omni==0.31.0rc1`. These are the same versions as the
  XPU run.
- The XPU run also used diffusers 0.43.0, transformers 5.17.0, peft 0.18.1 and Pillow 13.0.0. vllm-omni 0.31.0rc1
  declares `diffusers==0.40.0` and `transformers<5.15`. Use the XPU versions (`pip install --no-deps`) and save the
  `pip check` output.
- Run `run_x2_nvidia.sh` with tags `B_base` and `B_pr`.
- **Expected:**
  - `B_pr`: all 3 cases `rc=0`; diff_nft has `lora_pool >= 1`, `cumem_assert 0` and `add_lora_failed 0`; rollout prints
    OCR scores.
  - `B_base`: fails or hangs. Record the first error and its file:line, or where it stopped (the last
    `CustomAsyncOmni` line before the `timeout 1500`).

## 4. Part C (optional): vLLM-Omni 0.34 + vLLM 0.34, pr only
Run only if A and B are done and time allows. Use `vllm==0.34.x` and `vllm-omni==0.34.0`, with tag `C_pr`. 0.34 uses
vLLM's allocator factory itself, so the PR's allocator hook is skipped there. Report what happens. This part is not
tested on XPU.

## 5. Report (one markdown file)
1. Environment per venv: python, torch, CUDA, NCCL, GPU model and memory, vllm, vllm-omni, diffusers, transformers,
   peft, Pillow. Save `pip freeze` per venv.
2. `git diff --stat 344f083 ab08333` output.
3. Part A table: one row per case, with base and pr `rc`, step metrics, counts, and **identical** or **differs**
   (quote the difference).
4. Part B table: the same columns. For `B_base`, give the first error and its file:line.
5. Part C, if run.
6. Anything unexpected, quoted from the logs.
