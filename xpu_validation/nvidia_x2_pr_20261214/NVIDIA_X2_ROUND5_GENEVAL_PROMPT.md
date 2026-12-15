# Task: NVIDIA round 5 for the X2 PR - install GenEval and run the 7th upstream example

Rounds 3 and 4 ran 6 of the 7 upstream Qwen-Image examples on NVIDIA. The 7th,
`examples/qwen-image-diffusion/flow_grpo_geneval_fsdp2_80GB.yaml`, was not run because its reward packages and model
files were not installed. This round installs them and runs that example, `main` vs the PR, for 5 steps, on vLLM-Omni
0.18 and 0.31. Same code, venvs, shrunk models, GPU check and hard rules as round 4. Report what happens; do not fix
ROLL or tune anything. If a setup step fails, report the step, the command and the last 30 lines of its log, and stop.

## The code under test (unchanged)
- base `344f083`, PR `49202c1`. The PR's GenEval change is one line in
  `roll/pipeline/diffusion/rewards/geneval_scorer.py` (crop box passed as a float tuple, for Pillow 13); the rest of the
  run goes through the same vLLM-Omni code as the other examples.

## Setup
```bash
cd $WORK && git -C ROLL fetch origin
git -C ROLL checkout -B validation/nvidia-x2-pr-20261214 origin/validation/nvidia-x2-pr-20261214
KIT=$WORK/ROLL/xpu_validation/nvidia_x2_pr_20261214
git -C $WORK/base log --oneline -1; git -C $WORK/pr2 log --oneline -1   # 344f083 / 49202c1
```

### 1. GenEval venvs (one per venv; the base venvs are not changed)
`setup_geneval_env.sh <base_venv> <geneval_venv>` makes a venv that sees every package of the base venv, then installs
the same versions as the XPU run: `mmengine 0.10.7`, `mmdet 3.3.0`, `mmcv 2.1.0` (built from source with ops; its
`setup.py` C++ standard is raised to c++20, as on XPU), `open_clip_torch 4.2.2`, `clip-benchmark 1.7.0`. torch, numpy,
vllm, vllm-omni, transformers, diffusers and Pillow are pinned to the base venv's versions.
```bash
export TORCH_CUDA_ARCH_LIST=<compute capability of your GPUs, e.g. 8.0>  MAX_JOBS=16
bash $KIT/setup_geneval_env.sh <venv A path> $WORK/venvA_geneval    # vLLM-Omni 0.18
bash $KIT/setup_geneval_env.sh <venv B path> $WORK/venvB_geneval    # vLLM-Omni 0.31
```
Each ends with `geneval env OK <mmcv> <mmdet> <torch>`. The mmcv build takes several minutes. Report the two
`constraints.txt` files and the final line. If the build fails with a C++ standard error, report it (do not change
the patch).

### 2. GenEval assets (public downloads, about 1.9 GB)
```bash
bash $KIT/get_geneval_assets.sh $WORK/models_dl/geneval_assets
```
It writes `mmdetection/configs` (mmdetection v3.3.0), the Mask2Former Swin-S COCO checkpoint and the CLIP
ViT-L/14 OpenAI weights, and prints two sha256 prefixes. Expected (same files as XPU):
`c9d0c4f21c47ecdf` (Mask2Former) and `c4e2d8e8f1a5bc97` (CLIP).

### 3. Local `openlm_hub`
ROLL's `GenevalRewardWorker` loads its assets through `openlm_hub.repo_download`, an internal package. The kit's
`geneval_stub/openlm_hub` returns the local asset directory instead; it is added with `EXTRA_PYTHONPATH`. No ROLL change.

## Run (GenEval case only, 5 steps)
```bash
export RAY_TMPDIR=/tmp/rx2_$USER X2_MAX_STEPS=5 CASE_TIMEOUT=2400 EXTRA_PYTHONPATH=$KIT/geneval_stub
source $WORK/venvA_geneval/bin/activate
bash $KIT/run_x2_examples.sh $WORK/base A5_base qi_flow_grpo_geneval
bash $KIT/run_x2_examples.sh $WORK/pr2  A5_pr   qi_flow_grpo_geneval
deactivate; source $WORK/venvB_geneval/bin/activate
bash $KIT/run_x2_examples.sh $WORK/base B5_base qi_flow_grpo_geneval
bash $KIT/run_x2_examples.sh $WORK/pr2  B5_pr   qi_flow_grpo_geneval
deactivate
```
Check first that `meta.txt` shows the expected vllm / vllm_omni versions for each tag.

## Pass rule
- **venv A:** `A5_pr` has the same `rc` as `A5_base`; 5/5 steps on both; the counts (`sleep`, `weights_reload`) are
  identical; `cumem_assert` 0; the metrics are identical apart from memory noise.
- **venv B:** `B5_pr` passes with 5/5 steps and the same counts as `A5_pr`; `B5_base` is expected to fail at engine
  start (`ModuleNotFoundError: ... async_omni_diffusion`), as in rounds 1-4.
- The GenEval reward runs: `GenevalRewardWorker` starts, and each step logs `reward/geneval_*/score/mean` metrics
  (`geneval_colors`, `geneval_counting`, `geneval_position`, ...; 0.0 is expected with the shrunk random model). No
  traceback from `geneval_scorer.py`.
- Only the 2 known teardown tracebacks may appear.

**XPU reference** (two Intel XPUs, vLLM-Omni 0.31, the PR, same config): rc 0, 5/5 steps, sleep 12, weights_reload
10, cumem_assert 0, traceback 0, peak memory flat at about 5.170 GB per step.

## Report (one markdown file)
1. `git log -1` of base and pr2; the two `constraints.txt`; the `geneval env OK` lines; the sha256 prefixes.
2. Table: tag | rc | steps | per-step metrics (score, loss, grad_norm, max memory) | counts | verdict.
3. Anything unexpected, quoted from the logs.
