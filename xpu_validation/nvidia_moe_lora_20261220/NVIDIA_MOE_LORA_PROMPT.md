# Task: check on CUDA whether LoRA reaches the expert layers of an MoE model with ROLL's FSDP2 backend

You are on an NVIDIA machine with at least 2 free GPUs (16 GB or more each). On Intel XPUs we saw that LoRA on an MoE
model works on the attention layers, but asking for the expert layers adds nothing and gives no warning. The cause looks
device-independent, but it has only been run on XPU. Run the same checks on CUDA and return one markdown report (format
in section 6), so we know whether CUDA behaves the same.

## 0. What we saw on XPU (measured, transformers 5.17.0, peft 0.12.0, vLLM 0.31.0)

FSDP2 training on one GPU, vLLM on the other, GRPO, 4 steps, LoRA rank 32:

| Case | Model | `lora_target` | Result | LoRA tensors synced to vLLM per step |
|---|---|---|---|---|
| L2_all_linear (control) | Qwen2.5-0.5B-Instruct (dense) | q/k/v/o + gate/up/down | 4/4 steps | 336 (192 attention + 144 MLP) |
| L10_moe_attn | MoE, 2 layers, 8 experts | q/k/v/o | 4/4 steps | 16 |
| L11_moe_all_linear | same MoE model | q/k/v/o + gate/up/down | 4/4 steps | 16, all in attention; no warning |

Direct check through ROLL's `setup_lora_training` on the same MoE model (CPU only):

| `lora_target` | Result |
|---|---|
| `o_proj,q_proj,k_proj,v_proj` | 16 LoRA tensors, all in attention, 1114112 trainable parameters |
| `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` | the same 16 tensors, 0 in the experts, 1114112 trainable parameters |
| `gate_proj,up_proj,down_proj` | `ValueError: Target modules {...} not found in the base model` |

- **Cause (from code).** The MoE block has no modules named `gate_proj`, `up_proj` or `down_proj`. Its weights are two
  fused parameters, `experts.gate_up_proj` and `experts.down_proj`. `setup_lora_training`
  (`roll/models/model_providers.py`) passes only `target_modules` to PEFT, and PEFT matches module names.
- **Versions.** The direct check gave the same result on transformers 5.17.0 and on ROLL's pin 5.2.0.
- **The MoE model** has the public `Qwen/Qwen3-30B-A3B` layout cut to 2 layers and 8 experts, with random weights. Its
  score stays 0, which is expected. These are functional checks.

## 1. Hard rules
- Do not edit any ROLL source file. Do not commit or push anything, and do not open issues or PRs.
- Before each GPU run, check with `nvidia-smi` that 2 GPUs are free, then export `CUDA_VISIBLE_DEVICES` with them. Use a
  short private `RAY_TMPDIR`. Never stop other users' processes, and never run `ray stop` machine-wide.
- If a run fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.

## 2. Setup
```bash
export WORK=<disk with >= 20 GB free>/nv_moe_lora && mkdir -p $WORK && cd $WORK
GIT_LFS_SKIP_SMUDGE=1 git clone -b validation/nvidia-moe-lora-20261220 https://github.com/Madhustat/ROLL_NEW.git ROLL
GIT_LFS_SKIP_SMUDGE=1 git -C ROLL worktree add $WORK/base 344f083      # upstream alibaba/ROLL main
KIT=$WORK/ROLL/xpu_validation/nvidia_moe_lora_20261220
```
- **ROLL code:** `base` is upstream `main` at `344f083`, with no patch. The XPU runs used `main` plus four XPU-enablement
  PRs; none of them changes `roll/models/model_providers.py`, where the LoRA setup lives.
- **venv N (same versions as the XPU run):** torch for CUDA, `vllm==0.31.x`, `transformers==5.17.0`, `peft==0.12.0`, and
  the rest of `requirements_common.txt`. If the machine still has this venv from the earlier VL check, reuse it. If
  5.17.0 cannot be installed, use any transformers >= 5.3 your vLLM accepts and record it.
- **venv P (ROLL's pin):** `requirements_torch2100_vllm.txt` as written (`transformers==5.2.0`, `peft==0.12.0`). Reuse it
  if it exists.
- Record the torch, transformers, peft and vllm versions of each venv.

## 3. Part A (required): direct check, no GPU, both venvs
The script loads the MoE layout from `$KIT/moe_config/config.json` with random weights (no download), applies ROLL's
`setup_lora_training` for three target lists, and prints which layers received LoRA adapters.
```bash
cd $WORK
CUDA_VISIBLE_DEVICES="" PYTHONPATH=$WORK/base <venv N python> $KIT/moe_lora_probe.py $KIT/moe_config 2>&1 | tee $WORK/partA_venvN.txt | grep -E "^(transformers|layer 0|\[)"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=$WORK/base <venv P python> $KIT/moe_lora_probe.py $KIT/moe_config 2>&1 | tee $WORK/partA_venvP.txt | grep -E "^(transformers|layer 0|\[)"
```
- If the import fails with `Either a revision or a version must be specified` (a `kernels` package that does not match
  that transformers version), rerun that command with `PROBE_NO_KERNELS=1` in front and record it.

**Expected (same as XPU):** the three result lines match the second table in section 0, and the `layer 0 mlp parameters`
line lists `experts.gate_up_proj` and `experts.down_proj`.

## 4. Part B (required): the same FSDP2 training runs on 2 GPUs, venv N
```bash
export PATH=<venv N>/bin:$PATH RAY_TMPDIR=/tmp/rml_$USER
bash $KIT/prepare.sh        # Qwen2.5-0.5B-Instruct + the random-weight MoE model into $WORK/rw/models
bash $KIT/run_moe_lora_nvidia.sh $WORK/base B L2_all_linear L10_moe_attn L11_moe_all_linear
```
- `prepare.sh` downloads `Qwen/Qwen2.5-0.5B-Instruct`, and only the public config and tokenizer of
  `Qwen/Qwen3-30B-A3B` (no weights). It then builds the MoE model with `build_shrunk_moe.py` (seed 0, about 1.5 GB).
- `run_moe_lora_nvidia.sh` copies the three configs into `$WORK/base/examples/moe_lora_2gpu/` (configs only, not code).
  It writes `$WORK/lora_out_B/<case>.log`, `.rc` and `.summary.txt`, and prints one line per case with the number of
  LoRA tensors synced per step.
- The three configs are the ones run on XPU. Only the model paths changed, to `$WORK/rw/models/...`.

**Expected (same as XPU):**
- All three cases: `rc=0`, 4 steps, 1 "pipeline complete" line.
- `LoRA synced`: `336 tensors x 4 steps` for L2, `16 tensors x 4 steps` for L10 and for L11.
- L11's log has no warning or error about `gate_proj`, `up_proj` or `down_proj`. Check with:
  ```bash
  sed 's/\x1b\[[0-9;]*m//g' $WORK/lora_out_B/L11_moe_all_linear.log | grep -iE "not found in the base model|target modules" | head
  ```
- For reference, `train_infer_kl` on XPU, step 0 to step 3: L2 5.1e-4 to 4.5e-4, L10 9.9e-4 to 1.5e-3, L11 9.5e-4 to
  1.3e-3.

## 5. Part C (optional): Part B on venv P
If time allows, repeat section 4 with venv P first on `PATH` and tag `C` instead of `B`. This shows the same on ROLL's
pinned stack.

## 6. Report (one markdown file)
1. Environment per venv: python, torch, CUDA, GPU count and memory, vllm, transformers, peft.
2. Part A: the printed lines from both venvs, in full.
3. Part B (and C if run): per case, `rc`, steps, the `LoRA synced` value, per-step `score`, `kl_loss` and
   `train_infer_kl` from `.summary.txt`, and the first error if any.
4. A one-line verdict per row:

   | Question | Verdict (YES / NO / NOT RUN) |
   |---|---|
   | Attention + expert names gives the same LoRA tensors as attention only (Part A) | |
   | Expert names alone are rejected as "not found in the base model" (Part A) | |
   | L10 and L11 sync the same number of LoRA tensors per step on CUDA (Part B) | |
   | The dense control L2 syncs 336 LoRA tensors per step on CUDA (Part B) | |
   | CUDA behaves the same as XPU overall | |

5. Anything unexpected, quoted from the logs.
