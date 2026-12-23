# XPU regression suite for the combined branch

This folder holds the test suite we run on two Intel XPUs against the combined branch, plus the results of the
2026-12-22 run. It is test-only: nothing outside `xpu_validation/` is changed by this commit.

## 1. What the branch contains

Branch `validation/combined-all-prs-20261222` = upstream `alibaba/ROLL` main `344f083` + our open PRs, merged in this order,
+ the three follow-up fixes, + this test folder.

| PR | Topic | Head |
|---|---|---|
| #11 | Intel XPU platform | `8310719` |
| #13 | explicit device placement (PR head before the follow-up) | `20e6b12` |
| #14 | Ulysses context parallel on XPU | `19b9ecd` |
| #12 | async partial rollout (with its test commit `fa96b2e`) | `8a0c4a2` |
| #17 | FSDP2 optimizer state restore | `9e5c61a` |
| #18 | SFT resume | `02a684f` |
| #19 | MoE dense first layer | `b520f10` |
| #20 | colocated diffusion transfer | `4c62a34` |
| #21 | VeOmni API compatibility | `7048177` |
| #24 | vLLM-Omni 0.31 for Qwen-Image | `5b9634b` |
| #9 | device-neutral platform calls (base of #11) | `d07cea9` |

Follow-up fixes on top (commits on this branch):

| Fix | Commit here | Filed as |
|---|---|---|
| Qwen-VL `mm_token_type_ids` for transformers >= 5.3 | `94d2efe` | #35 (`4683d02`, same patch) |
| HF auto `device_map` kept on the worker's XPUs | `0cfc438` + `21c363b` | #13 commit `b67fea2` (same change) |
| FSDP2 CPU-offload optimizer states stay on CPU | `060dd1b` | #37 (`57f210a`, same patch) |

## 2. Layout

```
run_suite.sh          one runner for every suite: ./run_suite.sh <suite> [case ...]
run_all.sh            all suites in order (core, lora, offload_ckpt, vl without video)
health_check.py       GPU health check run before and after every case
rlvr_metrics.py       per-step metrics and step counting from a ROLL log
core/                 91 cases: topology / recipe cases + upstream examples adapted to 2 XPUs
lora/                 13 LoRA cases (dense, tied weights, colocated DP/TP, seq packing, dynamic batch, Ulysses, save/resume, MoE, agentic)
offload_ckpt/         FSDP2 CPU-offload checkpoint save + resume (O_save, then O_resume from checkpoint-2)
vl/                   10 VL regression cases + async + DeepEyes + 2 video cases
tools/                model / data builders and CPU checks (see section 5)
results/              results.tsv of the 2026-12-22 run, one file per suite
pip_freeze_venv.txt   exact packages of the venv used
```

Each suite folder has `topology.list` (one case per line: `name|launcher|config|kind|steps|time limit s|stall s|flag`)
and `configs/` (the configs exactly as run; `__MODELS_DIR__`, `__DATA_DIR__`, `__OUT_DIR__`, `__CKPT__`,
`__MOE_MODEL_DIR__` and `__JUDGE_MODEL_DIR__` are filled in by the runner).

## 3. How to run

```bash
git fetch https://github.com/Madhustat/ROLL_NEW.git validation/combined-all-prs-20261222
git worktree add <dir> FETCH_HEAD          # or: git checkout FETCH_HEAD
cd <dir>/xpu_validation/regression_20261222

./run_suite.sh core                        # one suite, in the background (follow: tail -f $WORK/suite.out)
SUITE_FG=1 ./run_suite.sh lora L2_all_linear L10_moe_attn   # selected cases, in the foreground
SUITE_FG=1 ./run_suite.sh offload_ckpt     # O_save then O_resume
SUITE_FG=1 ./run_suite.sh vl VL_distill    # one VL case
SUITE_FG=1 EXTRA_ENV="FORCE_QWENVL_VIDEO_READER=decord" ./run_suite.sh vl VL_video_qwen3vl_2b   # video case
./run_all.sh                               # everything, in the foreground (about a day)
RESUME=1 ./run_all.sh                      # continue, skipping cases that already passed
```

- Results: `$WORK/results.tsv` (columns: time, case, result, rc, steps, seconds, gpu_faults, health, placement, error).
  Logs and a short `summary.txt` per case: `$WORK/runs/<case>/`.
- Stop after the current case: `touch $WORK/STOP` (with `run_all.sh`, `touch $REGR_BASE/STOP` stops between suites).
- Only one suite runs at a time. Before each case the runner waits until no process uses the GPUs for 60 s, so it does
  not disturb other users; `IGNORE_GPU_PIDS="<pid> ..."` lists GPU processes it may ignore (for example a suspended job).
- At start it stops leftover processes of an earlier suite run (marked with `SUITE_MARKER` in their environment) and
  only those.
- GPU fault detection reads `dmesg` through `sudo -n`; without it, faults are not detected but cases still run.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ROLL_DIR` | this checkout | ROLL tree under test |
| `WORK` | `$HOME/roll_xpu_regression/work_<suite>` | work dir (configs, logs, results, caches) |
| `REGR_BASE` | `$HOME/roll_xpu_regression` | parent of the work dirs for `run_all.sh` |
| `VENV` | `/madhu_Roll/stage1_20261102/venv` | Python venv (see section 4) |
| `ONECCL_LIB` | `/madhu_Roll/oneccl_2022_0_0/x/oneccl-2022.0.0.data/data/lib` | oneCCL 2022.0.0, preloaded |
| `MODELS_DIR` | core/lora/offload_ckpt: `/madhu_Roll/stage1_20261102/roll_work/models`; vl: `/madhu_Roll/vl_check_20261216/models` | models |
| `DATA_DIR` | core/lora/offload_ckpt: `/madhu_Roll/stage1_20261102/roll_work/data`; vl: `/madhu_Roll/vl_check_20261216/data` | datasets |
| `EXTRA_DATA_DIR` | `/madhu_Roll/stage1_20261102/data` | extra datasets (core) |
| `MOE_MODEL_DIR` | `/madhu_Roll/roll_xpu_fsdp2_moe_diff_20261204/moe/models/Qwen3-30B-A3B-shrunk-2l-8e` | MoE model for L10/L11 |
| `JUDGE_MODEL_DIR` | local Qwen2.5-0.5B-Instruct snapshot | DeepEyes judge |
| `KERNELS_SEED` | core: `/madhu_Roll/xpu_explicit_device_placement_20261111/cache/hf_kernels`; others: `/madhu_Roll/lora_check_20261216/work/cache/hf_kernels` | offline HF kernels cache (flash-attn2 for XPU) |
| `CKPT_STEP` | 1 (offload_ckpt: 2) | checkpoint step loaded by resume cases |
| `RAY_OBJ_BYTES` | vl: 8000000000 | Ray object store size |
| `EXTRA_ENV` | empty | extra `NAME=value` pairs for the ROLL process |
| `MIN_RAM_GB` | 10 | stop a case when available host RAM drops below this |
| `SUITE_FG`, `RESUME`, `IGNORE_GPU_PIDS` | unset | see above |

The runner always sets `CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD` and `CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD` to 8 GiB,
`HF_HUB_OFFLINE=1`, and starts its own Ray head on port 6397 with 2 GPUs.

## 4. Environment

- 2 Intel XPUs, one node.
- venv `/madhu_Roll/stage1_20261102/venv`: torch 2.14.0+xpu, vLLM 0.31.0+xpu, transformers 5.17.0, peft 0.12.0,
  ray 2.48.0, kernels 0.16.2. Full list: `pip_freeze_venv.txt`.
- oneCCL 2022.0.0 preloaded (`LD_PRELOAD` of `libccl.so.2` and `libccl.so.1` from `ONECCL_LIB`).
- Video cases need `FORCE_QWENVL_VIDEO_READER=decord` (torchcodec has no FFmpeg libraries in this venv).

## 5. Models, data and tools

- Core / LoRA / offload: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Qwen2.5-VL-3B-Instruct, Qwen3-0.6B under `MODELS_DIR`;
  datasets under `DATA_DIR` and `EXTRA_DATA_DIR`.
- VL: Qwen2-VL-2B, Qwen2.5-VL-3B, Qwen3-VL-2B (Instruct) and their 8-layer copies under the VL `MODELS_DIR`; datasets
  `geo3k_imgurl_processed`, `geoqa_small`, `orsta`, `deepeyes`, `video_synth` under the VL `DATA_DIR`.
- `tools/shrink_vl.py <src> <dst> 8`: 8-layer copy of a Qwen-VL model (real weights, full vision tower).
- `tools/build_shrunk_moe.py <public_cfg_dir> <out> 2`: random-init 2-layer, 8-expert copy of a public MoE layout
  (Qwen3-30B-A3B); rebuilding with the same seed is byte-identical. Scores stay 0 with random weights; the LoRA cases
  check that training and weight sync run.
- `tools/make_video_synth.py <out_dir>`: synthetic Video-R1-format clips for the video cases.
- `tools/mock_visual_cpu.py`: CPU check of ROLL's mock vision forward on the 8-layer models (shows the upstream video bug).
- `tools/cpu_vl_position_ids/`: CPU check of the Qwen-VL position ids (#35): `vl_rope_cases.py <model> <out.pt>`,
  `vl_rope_same_inputs.py <model> <inputs.pt> <out.pt>`, `compare.py <a.pt> <b.pt> <image_token_id> <video_token_id>`.

## 6. Pass criteria

- RLVR cases: rc 0, "pipeline complete", and every step finished (or skipped by ROLL itself when all responses are
  masked; shown as `PASS(1 step skipped by ROLL: ...)`).
- Other cases: rc 0 and no `Error`/`Exception` line.
- Every case also needs no xe GPU fault and a passing health check afterwards.

## 7. Results of the 2026-12-22 run (tree `21c363b`)

| Suite | Result |
|---|---|
| core | 91 cases: 87 PASS (6 of them with 1 step skipped by ROLL), 4 FAIL |
| lora | 13/13 PASS |
| offload_ckpt | 2/2 PASS |
| vl | 10 regression cases: see `results/vl.tsv` (the run was still going when this was committed) |
| vl gap cases | async x2 PASS, DeepEyes PASS, video x2 FAIL |

The 4 core failures also fail on the earlier baseline (2026-11-14), before these PRs:

| Case | Error |
|---|---|
| SFT_1xpu | time limit (the 1-XPU SFT run is slower than the limit) |
| AG_frozen_lake_gigpo | `AttributeError: 'Tensor' object has no attribute 'astype'` |
| AG_sokoban_native | `AttributeError: 'Tensor' object has no attribute 'astype'` |
| AG_sokoban_agent_runner | `AssertionError` in `RolloutScheduler.initialize()` |

The 2 video cases fail on two upstream ROLL bugs, confirmed on CUDA as well: the FSDP2 mock vision forward uses
`self.visual` (the vision tower is `self.model.visual` in transformers 5.x), and the collator sends video metadata to
vLLM only for Qwen3-VL, which vLLM >= 0.31 needs for Qwen2/2.5-VL too. In `results/vl_gaps.tsv` the earlier FAIL lines
are from setup runs (video reader, DeepEyes config); the latest line per case is the result.
