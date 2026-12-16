# Task: NVIDIA round 6 for the X2 PR - the GenEval example on vLLM-Omni 0.18

Round 5 passed the GenEval example on vLLM-Omni 0.31 (venv B). On 0.18 (venv A) it could not run: `mmcv` must be
compiled with a CUDA compiler whose major version matches torch, and venv A's torch is CUDA 12.8 while the container
only has nvcc 13.2. This round installs a CUDA 12.8 compiler in a user folder (no root), builds the GenEval venv for
venv A, and runs the GenEval example on `main` and the PR. Same code, models, GPU check and hard rules as before. Do
not fix ROLL or tune anything; if a setup step fails, report the step, the command and the last 30 lines of its log,
and stop.

## Kit changes since round 5 (from your round-5 notes)
- `setup_geneval_env.sh` pins `scipy<1.15` / `scikit-learn<1.6` only when the base venv has numpy 1.x.
- It copies the base venv's console scripts (`ray`, ...) into the GenEval venv with the first line pointing at the
  GenEval python (your round-5 fix), so ROLL never starts the system Ray and its workers see the GenEval packages.
- It takes `CUDA_HOME` for the mmcv build, builds from a fresh source copy per venv, and prints torch's CUDA version
  next to the nvcc version before building.

## Setup
```bash
cd $WORK && git -C ROLL fetch origin
git -C ROLL checkout -B validation/nvidia-x2-pr-20261214 origin/validation/nvidia-x2-pr-20261214
KIT=$WORK/ROLL/xpu_validation/nvidia_x2_pr_20261214
git -C $WORK/base log --oneline -1; git -C $WORK/pr2 log --oneline -1   # 344f083 / 49202c1
```

### 1. CUDA 12.8 compiler in a user folder
```bash
cd $WORK && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
./bin/micromamba create -y -p $WORK/cuda128 -c nvidia/label/cuda-12.8.1 \
    cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev
$WORK/cuda128/bin/nvcc --version | tail -2      # must say release 12.8
```
If micromamba is not allowed, any CUDA 12.x toolkit you can install without root is fine; report which.

### 2. GenEval venv for venv A
```bash
export TORCH_CUDA_ARCH_LIST=<compute capability of your GPUs, e.g. 8.0>  MAX_JOBS=16
rm -rf $WORK/venvA_geneval
CUDA_HOME=$WORK/cuda128 bash $KIT/setup_geneval_env.sh <venv A path> $WORK/venvA_geneval
```
It prints `torch CUDA: 12.8 | nvcc: release 12.8` before the build and ends with `geneval env OK <mmcv> <mmdet> <torch>`.
The assets from round 5 (`$WORK/models_dl/geneval_assets`) are reused.

## Run (GenEval case only, 5 steps)
```bash
export RAY_TMPDIR=/tmp/rx2_$USER X2_MAX_STEPS=5 CASE_TIMEOUT=2400 EXTRA_PYTHONPATH=$KIT/geneval_stub
source $WORK/venvA_geneval/bin/activate; which ray
bash $KIT/run_x2_examples.sh $WORK/base A6_base qi_flow_grpo_geneval
bash $KIT/run_x2_examples.sh $WORK/pr2  A6_pr   qi_flow_grpo_geneval
deactivate
```
`which ray` must point into `$WORK/venvA_geneval/bin`. Check that `meta.txt` shows vllm / vllm_omni 0.18.

## Pass rule
- `A6_pr` has the same `rc` as `A6_base`; 5/5 steps on both; `sleep` and `weights_reload` identical; `cumem_assert` 0;
  the metrics identical apart from memory noise.
- `A6_pr` counts equal round 5 `B5_pr` (sleep 12, weights_reload 10).
- `GenevalRewardWorker` starts and each step logs `reward/geneval_*/score/mean` (0.0 expected with the shrunk model).
  No traceback from `geneval_scorer.py`.
- Only the 2 known teardown tracebacks may appear.

## Report (one markdown file)
1. `nvcc --version` of `$WORK/cuda128`; the `torch CUDA | nvcc` line; `constraints_venvA_geneval.txt`; the
   `geneval env OK` line.
2. Table: tag | rc | steps | per-step metrics (score, loss, grad_norm, max memory) | counts | verdict, with `B5_pr` from
   round 5 as a reference row.
3. Anything unexpected, quoted from the logs.
