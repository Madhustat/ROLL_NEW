# Task: check on NVIDIA whether two ROLL video RLVR failures are upstream bugs

On two Intel XPUs, video RLVR with FSDP2 fails in two ways. Neither failure is in code that our PRs or fixes change. This
check asks whether the same failures happen on CUDA, and whether the first one also happens on ROLL's pinned
transformers (5.2.0). Return one markdown report (format in section 6).

Use the same machine, `$WORK`, worktrees (`base`, `all3`), models and venvs (P and N) as the earlier check
(`validation/nvidia-vl-regression-20261221`).

## 0. The two failures seen on XPU (measured)

| # | Model | Where | Error |
|---|---|---|---|
| 1 | Qwen3-VL-2B | training, first `compute_log_probs` (vLLM video generation before it works) | `AttributeError: 'FSDPQwen3VLForConditionalGeneration' object has no attribute 'visual'` |
| 2 | Qwen2.5-VL-3B | vLLM generation | `ValueError: Video metadata is required but not found in mm input` |

- **Failure 1.** For a batch with videos and no images, FSDP2 passes `force_vit_image=True`. ROLL's `patch_model` then runs a
  dummy vision forward, `_handle_missing_visual` in `roll/models/model_providers.py`.
  - That helper calls `self.visual`. In transformers 5.x the vision tower is only at `self.model.visual`.
  - On XPU this also fails on CPU, with no GPU, for Qwen2-VL, Qwen2.5-VL and Qwen3-VL.
- **Failure 2.** vLLM 0.31 requires video metadata for Qwen2.5-VL (`video_needs_metadata`). ROLL's collator only passes
  video metadata for Qwen3-VL, and the Video-R1 data hook sets `video_meta_keys=[]`.

`patches/test_mock_visual.patch` is a **test-only** change to `_handle_missing_visual`. It looks up `self.model.visual`
and accepts a `ModelOutput` return. It is used only in the CPU check (V1). It is not a proposed fix.

## 1. Hard rules
- Do not edit any ROLL source file, except by applying `test_mock_visual.patch` to the throwaway copy in V1. Do not commit
  or push anything, and do not open issues or PRs.
- Before each GPU run, check with `nvidia-smi` that 2 GPUs are free, then export `CUDA_VISIBLE_DEVICES` with them. Use a short
  private `RAY_TMPDIR`. Never stop other users' processes, and never run `ray stop` machine-wide.
- If a run fails, record the first error line and the first traceback (file:line), then move on. Do not try to fix it.
- **Priority order if time is short:** V2 on `base` with venv P, then V1, then V2 on `all3` with venv N.

## 2. Setup
```bash
cd $WORK/ROLL
git fetch origin validation/nvidia-vl-video-20261222
GIT_LFS_SKIP_SMUDGE=1 git worktree add $WORK/kitv FETCH_HEAD
KITV=$WORK/kitv/xpu_validation/nvidia_vl_video_20261222
GIT_LFS_SKIP_SMUDGE=1 git worktree add $WORK/base_mv 344f083 && git -C $WORK/base_mv apply $KITV/patches/test_mock_visual.patch
git -C $WORK/base_mv diff --stat | tail -1          # must be: 1 file changed, 18 insertions(+), 35 deletions(-)
python $KITV/make_video_synth.py $WORK/rw/data/video_synth   # 32 short clips + video_synth_32.json
```
- `make_video_synth.py` needs `opencv-python` and `numpy`. It writes clips in the Video-R1 format: a moving ball (multiple
  choice) or blinking squares (numerical).
- **Video reader.** In both venvs, `pip install decord` if it is missing, and `export FORCE_QWENVL_VIDEO_READER=decord`
  for every run. XPU used decord, because `torchcodec` could not load the FFmpeg libraries there.
- Record whether `python -c "import decord, torchcodec"` works in each venv.

## 3. Part V1 (CPU, no GPU): the dummy vision forward
```bash
for t in base base_mv; do
  for v in P N; do   # activate the venv first; CUDA_VISIBLE_DEVICES="" keeps it on CPU
    echo "== $t venv $v"; CUDA_VISIBLE_DEVICES="" PYTHONPATH=$WORK/$t python $KITV/mock_visual_cpu.py $WORK/rw/models
  done
done
```
**Expected (from XPU and from code):**
- `base`, both venvs: `AttributeError: ... has no attribute 'visual'` for all three models.
- `base_mv`: Qwen2-VL and Qwen2.5-VL `OK, vision params with grad N/N`. Qwen3-VL fails with
  `ValueError: You must specify exactly one of input_ids or inputs_embeds`, because `forward_patch` passes both, and
  `Qwen3VLModel.forward` rejects that.
- XPU measured with venv N only: the transformers 5.2.0 lines are new.

## 4. Part V2 (2 GPUs): video RLVR, 4 steps
Runner: `bash $KITV/run_regression.sh <worktree> <tag> <case> [case ...]`. This is the same runner as the earlier kit, with
the video configs. Run it with the venv's `python` first on `PATH` and with `export RAY_TMPDIR=/tmp/rvv_$USER`.
```bash
# venv P (transformers 5.2.0, vLLM 0.19): upstream main
bash $KITV/run_regression.sh $WORK/base V2_base_P VL_video_qwen3vl_2b VL_video_3b_lora
# venv N (transformers 5.17, vLLM 0.31): the combined tree from the earlier check (#11 + #13 + the three fixes)
bash $KITV/run_regression.sh $WORK/all3 V2_all3_N VL_video_qwen3vl_2b VL_video_3b_lora
```
**Expected:**
- `all3` with venv N, as on XPU (XPU ran the same fixes on top of all open PRs):
  - Qwen3-VL: vLLM generates, then failure 1 in `compute_log_probs`.
  - Qwen2.5-VL: failure 2 in vLLM generation.
- `base` with venv P is not measured on XPU:
  - from code, Qwen3-VL should reach failure 1;
  - whether vLLM 0.19 needs the Qwen2.5-VL video metadata is unknown.
- If a case passes, report its steps. That is a valid result too.

## 5. Case list

| Case | What it is |
|---|---|
| VL_video_qwen3vl_2b | `VL_qwen3vl_2b_math` with the data hook and reward of upstream `examples/video-rlvr/video_r1.yaml` (`video_r1_get_data_kwargs`, `VideoR1RewardWorker`); 2 fps, at most 8 frames per clip |
| VL_video_3b_lora | the same on `VL_3b_lora_math` (Qwen2.5-VL-3B LoRA) |

## 6. Report (one markdown file)
1. Environment per venv: python, torch, CUDA, GPU count and memory, vllm, transformers, and whether decord and torchcodec import.
2. V1 table: tree x venv x model, with OK or the error line.
3. V2 table: tree x venv x case, with `rc`, steps, and the first error and traceback file:line.
4. A one-line verdict per row:

   | Question | Verdict (YES / NO / NOT RUN) |
   |---|---|
   | V1: on `base`, the dummy vision forward fails with `no attribute 'visual'` on transformers 5.2.0 | |
   | V1: the same on transformers 5.17 | |
   | V2: Qwen3-VL video fails with `no attribute 'visual'` on `base` with venv P | |
   | V2: `all3` with venv N shows the same two failures as XPU | |
   | V2: Qwen2.5-VL video fails with `Video metadata is required` on vLLM 0.19 | |

5. Anything unexpected, quoted from the logs.
