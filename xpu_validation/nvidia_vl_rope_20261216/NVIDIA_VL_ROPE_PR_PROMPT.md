# Task: NVIDIA check of three ROLL fixes (Qwen-VL position ids, hf_infer placement, FSDP2 CPU-offload states)

You are on an NVIDIA machine with at least 2 free GPUs (24 GB or more each) and at least 64 GB of free host RAM. Check
the fixes below against their bases, then return one markdown report (format in section 9). The XPU side is done; this
run decides which fix options go upstream.

## 0. What is being checked

| # | Fix | Base | Tree in this kit | Question for CUDA |
|---|---|---|---|---|
| 1 | **VL fix** (commit `4683d02`, 1 file, +20/-19, `roll/models/model_providers.py`) | upstream `main` `344f083` | `pr` | Does `main` fail and the fix pass on transformers >= 5.3? Is the fix a no-op on transformers 5.2.0? |
| 2 | **hf_infer placement**, option B (platform hook) and option C (`hf_strategy`) | PR #13 head `20e6b12` | `p13`, `p13B`, `p13C` | Are #13, B and C all no-ops on CUDA? |
| 3 | **FSDP2 CPU-offload optimizer states**, option 1 (`load_states`) and option 2 (distill worker) | `4683d02` | `off1`, `off2` | Does CUDA hit the same bug, and do both options fix it without changing RLVR? |

Background, measured on XPU:
- **Fix 1.** transformers 5.3.0 and later make `mm_token_type_ids` a required argument of `get_rope_index` for Qwen2-VL,
  Qwen2.5-VL and Qwen3-VL. The new `get_rope_index` also calls `self.get_vision_position_ids`. ROLL calls it without the
  argument, on a dummy `self`. Every VL pipeline then fails at its first batch with
  `TypeError: ...get_rope_index() missing 1 required positional argument: 'mm_token_type_ids'`.
  - ROLL pins `transformers==5.2.0`, but vLLM 0.31 declares `transformers>=5.10.4`.
  - The fix builds `mm_token_type_ids` from `input_ids` (0 text, 1 image token 151655, 2 video token 151656) only when
    the signature has that parameter. It binds `get_vision_position_ids` only when the class has it.
  - On 5.2.0 both checks are false, so the call is unchanged.
- **Fix 2.** PR #13 keeps every XPU visible to each worker. HF `device_map="balanced"`, ROLL's default for `hf_infer`
  models, then spread the reference model over both XPUs, and rank 1 failed with
  `index is on xpu:1, different from other tensors on xpu:0`. On CUDA each worker sees one GPU, so CUDA should show no
  split and no change from #13, B or C.
- **Fix 3.** With `offload_policy: true`, FSDP2's CPU offload runs Adam on the CPU, but `load_states()` moved the
  optimizer states to the GPU. The distill worker calls `load_states()` with `include=None`, so the 2nd student step
  failed with `Expected all tensors to be on the same device, but found at least two devices, xpu:0 and cpu!` in
  `torch/optim/adam.py`. This is generic, so CUDA should fail the same way on `pr`.

## 1. Hard rules
- Do not edit any ROLL source file. Do not commit or push anything, and do not open issues or PRs.
- Within one part, every tree uses the same venv and the same 2 GPUs. Only the worktree changes.
- Before each run, check with `nvidia-smi` that 2 GPUs are free, then export `CUDA_VISIBLE_DEVICES` with them. Use a short
  private `RAY_TMPDIR`. Never stop other users' processes, and never run `ray stop` machine-wide.
- If a run fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.
- **Priority order if time is short:** A, B, E1, E2, C, then D.

## 2. Setup
```bash
export WORK=<disk with >= 150 GB free>/nv_vl_check && mkdir -p $WORK && cd $WORK
GIT_LFS_SKIP_SMUDGE=1 git clone -b validation/nvidia-vl-rope-20261216 https://github.com/Madhustat/ROLL_NEW.git ROLL
cd $WORK/ROLL
git fetch https://github.com/alibaba/ROLL.git main
git fetch origin xpu/explicit-device-placement          # PR #13 head 20e6b12
KIT=$WORK/ROLL/xpu_validation/nvidia_vl_rope_20261216
export GIT_LFS_SKIP_SMUDGE=1
git worktree add $WORK/base 344f083
git worktree add $WORK/pr   4683d02
git worktree add $WORK/p13  20e6b12 && git -C $WORK/p13  cherry-pick -n 4683d02
git worktree add $WORK/p13B 20e6b12 && git -C $WORK/p13B cherry-pick -n 4683d02 && git -C $WORK/p13B apply $KIT/patches/optB_hf_device_map_hook.patch
git worktree add $WORK/p13C 20e6b12 && git -C $WORK/p13C cherry-pick -n 4683d02 && git -C $WORK/p13C apply $KIT/patches/optC_hf_strategy_one_device.patch
git worktree add $WORK/off1 4683d02 && git -C $WORK/off1 apply $KIT/patches/offload1_keep_optimizer_cpu.patch
git worktree add $WORK/off2 4683d02 && git -C $WORK/off2 apply $KIT/patches/offload2_distill_load_like_rlvr.patch
```

These trees are local only. Check them; each line must print exactly the value shown:
```bash
git diff --stat 344f083 4683d02 | tail -1             # 1 file changed, 20 insertions(+), 19 deletions(-)
git -C $WORK/p13  diff --stat HEAD | tail -1          # 1 file changed, 20 insertions(+), 19 deletions(-)
git -C $WORK/p13B diff --stat HEAD | tail -1          # 3 files changed, 39 insertions(+), 22 deletions(-)
git -C $WORK/p13C diff --stat HEAD | tail -1          # 2 files changed, 24 insertions(+), 19 deletions(-)
git -C $WORK/off1 diff --stat | tail -1               # 1 file changed, 1 insertion(+), 3 deletions(-)
git -C $WORK/off2 diff --stat | tail -1               # 1 file changed, 1 insertion(+), 1 deletion(-)
bash $KIT/prepare_data.sh                              # models and data into $WORK/rw/models and $WORK/rw/data
```

Models: Qwen2.5-VL-3B-Instruct, Qwen2-VL-2B-Instruct, Qwen3-VL-2B-Instruct. Data: Orsta
`train/train_math_mmmath_3539.parquet` (65993198 bytes), geo3k (`VeraIsHere/geo3k_imgurl_processed`), and the first 16
rows of `leonardPKU/GEOQA_R1V_Train_8K`.

**venv N (new transformers):** torch for CUDA, `vllm==0.31.x`, `transformers==5.17.0` (same as the XPU run), `peft`, and
the rest of `requirements_common.txt`. If 5.17.0 cannot be installed, use any transformers >= 5.3 that your vLLM accepts
and record it.

**venv P (the pin):** `requirements_torch2100_vllm.txt` as written (torch 2.10, `transformers==5.2.0`, the vLLM pip
resolves with it). Record the vLLM version.

Runner: `bash $KIT/run_vl_nvidia.sh <worktree> <tag> <case> [case ...]`.
- It copies the kit configs into `<worktree>/examples/vl_2gpu/`. These are configs only, not code.
- It writes `$WORK/vl_out_<tag>/<case>.log`, `.rc` and `.summary.txt` (per-step metrics, steps completed).
- It prints one line per case.
- Run it with the venv's `python` first on `PATH`, and with `export RAY_TMPDIR=/tmp/rvl_$USER`.

## 3. Part A (required): CPU only, no GPU
For each model, run the provider on 5 fixed inputs (text only, one image, two images, batch of 2 with left padding,
video) and save the position ids. Use `CUDA_VISIBLE_DEVICES=""` and `PYTHONPATH=<that worktree>` for every command.
```bash
for m in Qwen2.5-VL-3B-Instruct Qwen2-VL-2B-Instruct Qwen3-VL-2B-Instruct; do M=$WORK/rw/models/$m; O=$WORK/cpu/$m; mkdir -p $O
  (cd $WORK/pr   && PYTHONPATH=$WORK/pr   <venv N python> $KIT/cpu/vl_rope_cases.py $M $O/A_pr_new.pt)
  (cd $WORK/base && PYTHONPATH=$WORK/base <venv N python> $KIT/cpu/vl_rope_cases.py $M $O/C_base_new.pt)
  (cd $WORK/base && PYTHONPATH=$WORK/base <venv P python> $KIT/cpu/vl_rope_cases.py $M $O/B_base_pin.pt)
  (cd $WORK/pr   && PYTHONPATH=$WORK/pr   <venv P python> $KIT/cpu/vl_rope_cases.py $M $O/D_pr_pin.pt)
  (cd $WORK/pr   && PYTHONPATH=$WORK/pr   <venv N python> $KIT/cpu/compare.py $O/A_pr_new.pt $O/B_base_pin.pt 151655 151656)
  (cd $WORK/pr   && PYTHONPATH=$WORK/pr   <venv N python> $KIT/cpu/compare.py $O/D_pr_pin.pt $O/B_base_pin.pt 151655 151656)
done
```

**Pass rule (A):**
- `C_base_new` fails every case with the `mm_token_type_ids` TypeError.
- `A vs B`: position ids IDENTICAL on every case, and "our mm_token_type_ids vs processor" IDENTICAL on every case.
- `D vs B`: IDENTICAL on every case.
- **Known exception (seen on XPU):** Qwen3-VL `video` has a different length, 127 on 5.17 vs 125 on 5.2.0, because the
  5.17 processor emits 2 more tokens. Check it with the same inputs on both sides:
  ```bash
  M=$WORK/rw/models/Qwen3-VL-2B-Instruct; O=$WORK/cpu/Qwen3-VL-2B-Instruct
  (cd $WORK/pr   && PYTHONPATH=$WORK/pr   <venv N python> $KIT/cpu/vl_rope_same_inputs.py $M $O/in_new.pt $O/S_pr_new.pt)   # creates in_new.pt
  (cd $WORK/base && PYTHONPATH=$WORK/base <venv P python> $KIT/cpu/vl_rope_same_inputs.py $M $O/in_new.pt $O/S_base_pin.pt)
  ```
  Then compare the two saved tensors per case with `torch.equal`. On XPU, `video` and `image_and_text` were both
  IDENTICAL.

## 4. Part B (required): GPU, venv N, base vs pr
`VL_3b_math` is upstream `examples/qwen2_5-vl-3B-rlvr_fsdp2/rlvr_fsdp2_offload.yaml` adapted to 2 GPUs:
- math domain only;
- training and reference on GPU 0 with FSDP2 CPU offload, vLLM on GPU 1;
- sdpa instead of fa2;
- 4 steps, rollout batch 8 x 4, prompt 1024, response 512.

This full 3B case could not finish on the XPU box (host RAM), so it matters most here.
```bash
bash $KIT/run_vl_nvidia.sh $WORK/base B_base VL_3b_math
bash $KIT/run_vl_nvidia.sh $WORK/pr   B_pr   VL_3b_math
```

**Expected:**
- `B_base` fails in `get_batch` with the `mm_token_type_ids` TypeError. Quote the first error and its file:line.
- `B_pr` has `rc=0`, 4/4 steps and "pipeline complete". Report `score`, `kl_loss` and `train_infer_kl` per step.

## 5. Part C (required): GPU, venv P (transformers 5.2.0), base vs pr
```bash
bash $KIT/run_vl_nvidia.sh $WORK/base C_base  VL_3b_math
bash $KIT/run_vl_nvidia.sh $WORK/pr   C_pr    VL_3b_math
bash $KIT/run_vl_nvidia.sh $WORK/base C_base2 VL_3b_math   # run-to-run noise
```

**Pass rule (C):**
- All three runs have `rc=0` and 4/4 steps.
- The `pr` vs `base` per-step metrics differ by no more than `base` vs `base2`. Report the max abs difference per key
  for both pairs.

## 6. Part E1 (required): hf_infer placement, venv N
```bash
for t in p13 p13B p13C; do bash $KIT/run_vl_nvidia.sh $WORK/$t E1_$t VL_2b_lora_coloc_dp2 VL_2b_lora_coloc_tp2 VL_3b_lora_math; done
bash $KIT/run_vl_nvidia.sh $WORK/p13 E1_p13_again VL_2b_lora_coloc_dp2 VL_2b_lora_coloc_tp2 VL_3b_lora_math   # noise
```
Then print the reference memory line from each log:
```bash
for t in p13 p13B p13C p13_again; do for c in VL_2b_lora_coloc_dp2 VL_2b_lora_coloc_tp2 VL_3b_lora_math; do
  echo "== $t $c"; sed 's/\x1b\[[0-9;]*m//g' $WORK/vl_out_E1_$t/$c.log | grep -oE "\[reference-[0-9]+-G[0-9]+.*compute_log_probs_start_onload, memory allocated \(GB\): [0-9.]+" | sed -E 's/\]\[PID [0-9]+\]//' | sort -u
done; done
```

**Pass rule (E1):**
- All runs have `rc=0` and 4/4 steps.
- The p13B and p13C per-step metrics differ from p13 by no more than p13 vs p13_again.
- The reference memory line shows the **whole** model on every rank for every tree: about 4.12 GB for the 2B cases and
  about 7.10 GB for the 3B case. Equal values across p13, p13B and p13C mean #13, B and C do not change CUDA placement.
- On XPU with #13 alone the 2B line read 2.02 / 2.09 GB (split), and rank 1 failed.

## 7. Part E2 (required): FSDP2 CPU-offload optimizer states, venv N
`VL_distill` is upstream `examples/distill/off_policy/vlm/distill_vl_fsdp2.yaml` adapted to 2 GPUs:
- 2B student on GPU 0 with FSDP2 CPU offload;
- 3B teacher on GPU 1;
- 4 student steps.

`VL_2b_math_qwen2vl` is RLVR with CPU offload. It checks that option 1 does not change RLVR.
```bash
bash $KIT/run_vl_nvidia.sh $WORK/pr   E2_pr    VL_distill VL_2b_math_qwen2vl
bash $KIT/run_vl_nvidia.sh $WORK/off1 E2_off1  VL_distill VL_2b_math_qwen2vl
bash $KIT/run_vl_nvidia.sh $WORK/off2 E2_off2  VL_distill VL_2b_math_qwen2vl
bash $KIT/run_vl_nvidia.sh $WORK/pr   E2_pr2   VL_2b_math_qwen2vl                  # RLVR noise
```

**Expected:**
- `E2_pr` `VL_distill` fails at the 2nd student step with the device error above, with `cuda:0` in place of `xpu:0`.
  Quote the first error and its file:line.
- `E2_off1` and `E2_off2` `VL_distill` both have `rc=0` and 4 student steps.
- `VL_2b_math_qwen2vl` per-step metrics on off1 and off2 differ from pr by no more than pr vs pr2.
- Report `train_infer_kl` for `VL_2b_math_qwen2vl`. On XPU it was 3.7e-3 to 6.5e-3 from step 0, about 10x the other VL
  runs (open item). The CUDA value tells us whether this is device-specific.

## 8. Part D (optional): additional cases, venv N, on `p13B` (VL fix + #13 + B)
These are the XPU matrix cases. Most are upstream Megatron VL examples converted to FSDP2. The 3B colocated cases could
not run on the XPU box (host RAM).
```bash
bash $KIT/run_vl_nvidia.sh $WORK/p13B D_p13B VL_qwen3vl_2b_math VL_rollout VL_sokoban_lora VL_geo3k_qwen3vl VL_3b_lora_coloc_dp2 VL_3b_lora_coloc_tp2
```

| Case | What it is | XPU result with the VL fix |
|---|---|---|
| VL_qwen3vl_2b_math | VL_3b_math with Qwen3-VL-2B | PASS 4/4 |
| VL_rollout | rollout-only VL pipeline | PASS 4/4 |
| VL_sokoban_lora | upstream qwen2.5-vl-3B-agentic on FSDP2, LoRA | PASS 4/4 |
| VL_geo3k_qwen3vl | upstream geo3k_multi_turn on FSDP2, Qwen3-VL-2B | PASS 3/3 |
| VL_3b_lora_coloc_dp2 | 3B LoRA, colocated, DP2 | not run (host RAM) |
| VL_3b_lora_coloc_tp2 | 3B LoRA, colocated, vLLM TP2 | not run (host RAM) |

Report `rc`, steps and the first error for each case.

## 9. Report (one markdown file)
1. Environment per venv: python, torch, CUDA, NCCL, GPU count and memory, host RAM, vllm, transformers, peft. Save
   `pip freeze` per venv.
2. The 6 `diff --stat` lines from section 2.
3. Part A table: model x case, with A vs B, D vs B and "our ids vs processor", plus the same-inputs check.
4. Part B and Part C tables: `rc`, steps, per-step `score`, `kl_loss` and `train_infer_kl`, and the first error. For C,
   the max abs difference per key for pr vs base and base vs base2.
5. Part E1 table: tree x case, with `rc`, steps, the reference memory line per rank, and the max metric difference vs
   p13 next to the p13 vs p13_again noise.
6. Part E2 table: tree x case, with `rc`, steps and the first error, plus the RLVR metric differences vs the noise.
7. Part D table, if run.
8. A one-line verdict per row:

   | Question | Verdict (YES / NO / NOT RUN) |
   |---|---|
   | VL fix: main fails and pr passes on transformers >= 5.3 | |
   | VL fix: no change on transformers 5.2.0 | |
   | #13, B and C: no change on CUDA (metrics and reference memory) | |
   | Offload bug reproduces on CUDA (pr distill fails at step 2) | |
   | Offload options 1 and 2 fix distill; RLVR unchanged | |

9. Anything unexpected, quoted from the logs.
