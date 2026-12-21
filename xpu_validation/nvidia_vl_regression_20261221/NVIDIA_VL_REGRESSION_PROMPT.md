# Task: NVIDIA regression check of three ROLL fixes applied together

You are on an NVIDIA machine with at least 2 free GPUs (24 GB or more each) and at least 64 GB of free host RAM. The
earlier check (`validation/nvidia-vl-rope-20261216`) tested each fix on its own tree. This run applies **all three fixes
together** on one tree and checks two things:
1. **No regression:** on ROLL's pinned transformers (5.2.0), where upstream `main` already works, the combined tree gives
   the same results as `main`.
2. **Everything runs:** on vLLM 0.31 with transformers 5.17, the combined tree passes every VL pipeline.

Return one markdown report (format in section 7).

## 0. The three fixes

| Fix | What it changes | File(s) |
|---|---|---|
| VL fix (commit `4683d02`) | Qwen-VL `get_rope_index` gets `mm_token_type_ids` on transformers >= 5.3 | `roll/models/model_providers.py` |
| hf_infer placement, option B | `Platform.get_hf_device_map_kwargs` hook; the base platform returns `{"device_map": device_map}`, so CUDA keeps today's behaviour | `roll/platforms/platform.py`, `roll/platforms/xpu.py`, `roll/models/model_providers.py` |
| FSDP2 CPU offload, option 1 | with `offload_policy: true`, `load_states()` leaves the optimizer states on the CPU, where CPU offload runs Adam | `roll/distributed/strategy/fsdp2_strategy.py` |

**The riskiest part is the offload fix**, because it changes a shared FSDP2 path. `load_states()` is also called:
- before an HF checkpoint save (`fsdp2_strategy.py`, `save_checkpoint`);
- by `load_states_partial` and by the worker-level `load_states`;
- by the distill worker before each train step.

The new cases `O_save` and `O_resume` cover the checkpoint path with CPU offload on:
- `O_save`: Qwen2.5-0.5B-Instruct, full fine-tune, FSDP2 CPU offload, 4 steps (0 to 3). It saves `checkpoint-2` after
  step 2, trains step 3 after that save, and saves `checkpoint-3`.
- `O_resume`: resumes from `checkpoint-2`, which loads the optimizer states with CPU offload on, and runs step 3.

XPU results (measured, on PR #13's base with and without the offload fix):
- `O_save` passes 4/4 on both trees: `checkpoint-2` and `checkpoint-3` saved, and step 3 trains after the save.
- `O_resume` passes 1/1 on both trees: `Loaded DCP checkpoint from .../checkpoint-2/dcp`, then step 3 trains, with no
  device error.
- These runs are not deterministic. Two runs of the same tree already differ at step 0, so compare against the
  run-to-run noise, not for exact equality.

## 1. Hard rules
- Do not edit any ROLL source file. Do not commit or push anything, and do not open issues or PRs.
- Within one part, every tree uses the same venv and the same 2 GPUs. Only the worktree changes.
- Before each run, check with `nvidia-smi` that 2 GPUs are free, then export `CUDA_VISIBLE_DEVICES` with them. Use a short
  private `RAY_TMPDIR`. Never stop other users' processes, and never run `ray stop` machine-wide.
- If a run fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.
- **Priority order if time is short:** R1, then R2.

## 2. Setup
```bash
export WORK=<disk with >= 150 GB free>/nv_vl_regression && mkdir -p $WORK && cd $WORK
GIT_LFS_SKIP_SMUDGE=1 git clone -b validation/nvidia-vl-regression-20261221 https://github.com/Madhustat/ROLL_NEW.git ROLL
cd $WORK/ROLL
git fetch https://github.com/alibaba/ROLL.git main
git fetch origin xpu/explicit-device-placement          # PR #13 head 20e6b12
KIT=$WORK/ROLL/xpu_validation/nvidia_vl_regression_20261221
export GIT_LFS_SKIP_SMUDGE=1
git worktree add $WORK/base 344f083
git worktree add $WORK/all3 20e6b12 && git -C $WORK/all3 cherry-pick -n 4683d02 \
  && git -C $WORK/all3 apply $KIT/patches/optB_hf_device_map_hook.patch \
  && git -C $WORK/all3 apply $KIT/patches/offload1_keep_optimizer_cpu.patch
git -C $WORK/all3 diff --stat HEAD | tail -1      # must be: 4 files changed, 40 insertions(+), 25 deletions(-)
bash $KIT/prepare_data.sh                          # models and data into $WORK/rw/models and $WORK/rw/data
```
- `base` is upstream `main`. `all3` is PR #13's head (#11 + #13) plus the three fixes.
- `all3` also contains #11 and #13. The earlier check showed that #13, B and C make no difference on CUDA.
- If the models and data from the earlier check are still on this machine, copy or link them into `$WORK/rw` instead of
  downloading again. The new text cases also need `Qwen2.5-0.5B-Instruct`, which `prepare_data.sh` downloads.

**venvs: reuse the two from the earlier check, including the packages you added to them.**
- **venv P:** transformers 5.2.0, vLLM 0.19.0, plus `tensorboard`.
- **venv N:** vLLM 0.31, transformers 5.17.0, plus `reasoning_gym`.
- Record the versions of each venv in the report.

Runner: `bash $KIT/run_regression.sh <worktree> <tag> <case> [case ...]`.
- It copies the kit configs into `<worktree>/examples/reg_2gpu/`. These are configs only, not code.
- It writes `$WORK/reg_out_<tag>/<case>.log`, `.rc` and `.summary.txt` (per-step metrics, steps completed).
- It prints one line per case. `O_resume` must come right after `O_save` in the same call.
- Run it with the venv's `python` first on `PATH`, and with `export RAY_TMPDIR=/tmp/rvr_$USER`.

## 3. Part R1 (required): no regression on transformers 5.2.0, venv P
```bash
CASES="VL_3b_math VL_3b_lora_math VL_2b_lora_coloc_dp2 VL_3b_lora_coloc_tp2 VL_rollout VL_sokoban_lora VL_geo3k_qwen3vl O_save O_resume VL_distill"
bash $KIT/run_regression.sh $WORK/base R1_base $CASES
bash $KIT/run_regression.sh $WORK/all3 R1_all3 $CASES
bash $KIT/run_regression.sh $WORK/base R1_base2 VL_3b_math VL_2b_lora_coloc_dp2 O_save O_resume   # run-to-run noise
```

**Expected:**
- Every case except `VL_distill`: `rc=0`, all steps, 1 "pipeline complete" line, on `base`, `all3` and `base2`.
- `VL_distill`:
  - on `base`, expect it to fail at the 2nd student step with `found at least two devices, cuda:0 and cpu!`. This is
    the offload bug.
  - on `all3`, expect `rc=0` and 4 student steps.
- `O_save`: 4 steps on `base` and `all3`, with `checkpoint-2` and `checkpoint-3` saved.
- `O_resume`: loads `checkpoint-2` and runs step 3, on `base` and `all3`. These cases are new.

**Pass rule (R1):**
- Per-step `score`, `kl_loss`, `train_infer_kl`, `entropy` and `resp_len` of `all3` differ from `base` by no more than
  the run-to-run noise.
- For the noise, use the `base` vs `base2` difference. Last time one noise pair was a little narrow, so also give the
  spread at step 0.
- In each VL log, the line `reference/compute_log_probs_start_onload, memory allocated (GB): X` shows the same X on
  `base` and `all3`.

## 4. Part R2 (required): everything runs on vLLM 0.31 / transformers 5.17, venv N
```bash
bash $KIT/run_regression.sh $WORK/all3 R2_all3 VL_3b_math VL_2b_math_qwen2vl VL_qwen3vl_2b_math VL_3b_lora_math \
  VL_2b_lora_coloc_dp2 VL_2b_lora_coloc_tp2 VL_3b_lora_coloc_dp2 VL_3b_lora_coloc_tp2 VL_rollout VL_sokoban_lora \
  VL_geo3k_qwen3vl VL_distill O_save O_resume
```

**Expected:** every case has `rc=0`, all steps, and 1 "pipeline complete" line, including `VL_distill`.
- `main` is not run here, because on transformers 5.17 it fails every VL case at the first batch (earlier check, Part B).

## 5. Case list

| Case | What it is |
|---|---|
| VL_3b_math | upstream `qwen2_5-vl-3B-rlvr_fsdp2/rlvr_fsdp2_offload.yaml` on 2 GPUs (3B, FSDP2 CPU offload) |
| VL_2b_math_qwen2vl | the same with Qwen2-VL-2B |
| VL_qwen3vl_2b_math | the same with Qwen3-VL-2B |
| VL_3b_lora_math | 3B LoRA, separate GPUs |
| VL_2b_lora_coloc_dp2 / tp2 | Qwen2-VL-2B LoRA, training and inference sharing both GPUs, DP2 / vLLM TP2 |
| VL_3b_lora_coloc_dp2 / tp2 | the same with 3B |
| VL_rollout | rollout-only VL pipeline |
| VL_sokoban_lora | upstream qwen2.5-vl-3B-agentic on FSDP2, LoRA |
| VL_geo3k_qwen3vl | upstream geo3k_multi_turn on FSDP2, Qwen3-VL-2B |
| VL_distill | upstream off-policy VL distill (2B student with FSDP2 CPU offload, 3B teacher) |
| O_save / O_resume | text RLVR, Qwen2.5-0.5B, full fine-tune with FSDP2 CPU offload: checkpoint save and training after it, then resume |

## 6. What not to worry about
- Score can stay at 0 on some cases (small batches, 4 steps). Compare against `base` and the noise, not an absolute value.
- `train_infer_kl` of about 4e-3 to 8e-3 on CPU-offload RLVR with vLLM 0.31 / transformers 5.17 was seen last time on
  both CUDA and XPU. It is a known open item, not caused by these fixes.

## 7. Report (one markdown file)
1. Environment per venv: python, torch, CUDA, GPU count and memory, host RAM, vllm, transformers, peft.
2. The `diff --stat` line of `all3`.
3. Part R1 table: case x tree (`base`, `all3`, `base2`), with `rc`, steps and the first error. Then the max abs
   per-step difference per metric for `all3` vs `base` and for `base` vs `base2`, plus the reference memory lines.
4. `O_save` / `O_resume` on `base` and `all3`: `rc`, steps, which checkpoint was loaded, and the first error if any.
5. Part R2 table: case, `rc`, steps, first error.
6. A one-line verdict per row:

   | Question | Verdict (YES / NO / NOT RUN) |
   |---|---|
   | R1: `all3` matches `base` within noise on every case that passes on `base` | |
   | R1: `VL_distill` fails on `base` and passes on `all3` | |
   | R1: `O_save` / `O_resume` pass on `all3` | |
   | R2: every case passes on `all3` | |

7. Anything unexpected, quoted from the logs.
