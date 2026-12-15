#!/usr/bin/env bash
# usage: setup_geneval_env.sh <base_venv> <geneval_venv>
# Creates <geneval_venv> on top of <base_venv> (a .pth file points at the base site-packages) and installs the GenEval
# reward packages there, without changing torch, numpy or vllm in the base venv. Same versions as the XPU run.
set -eu; BASE=$(cd "$1" && pwd); GV=$2; DL=${DL_DIR:-$WORK/downloads_geneval}; mkdir -p "$DL"
BPY=$BASE/bin/python; PYV=$($BPY -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
BSP=$($BPY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
$BPY -m venv --without-pip "$GV"
GSP=$("$GV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir('$BSP')" > "$GSP/zz_base.pth"
PY=$GV/bin/python
$PY -m pip --version || { echo "no pip reachable from $GV; install pip in the base venv or use: uv pip install --python $PY ..."; exit 1; }
$BPY -m pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio|numpy|triton|vllm|vllm-omni|transformers|diffusers|pillow)==' > "$DL/constraints.txt"
cat "$DL/constraints.txt"
$PY -m pip install -c "$DL/constraints.txt" mmengine==0.10.7 open_clip_torch==4.2.2 clip-benchmark==1.7.0 \
    "scipy<1.15" "scikit-learn<1.6" pycocotools shapely terminaltables matplotlib six tqdm ftfy regex
# mmcv 2.1.0 from source with ops; setup.py hardcodes c++14/17, newer torch headers need c++20 (same patch as on XPU)
[ -d "$DL/mmcv-2.1.0" ] || { curl -fL -o "$DL/mmcv-2.1.0.tar.gz" https://github.com/open-mmlab/mmcv/archive/refs/tags/v2.1.0.tar.gz; tar -xzf "$DL/mmcv-2.1.0.tar.gz" -C "$DL"; }
sed -i -e 's/-std=c++14/-std=c++20/g' -e 's/-std=c++17/-std=c++20/g' "$DL/mmcv-2.1.0/setup.py"
( cd "$DL/mmcv-2.1.0" && MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-16} \
    $PY -m pip install -c "$DL/constraints.txt" --no-build-isolation -v . ) > "$DL/mmcv_build.log" 2>&1 \
    || { echo "mmcv build failed, see $DL/mmcv_build.log"; tail -30 "$DL/mmcv_build.log"; exit 1; }
$PY -m pip install -c "$DL/constraints.txt" mmdet==3.3.0
$PY -c 'import mmcv, mmdet, mmengine, open_clip, clip_benchmark, torch; from mmcv.ops import nms; print("geneval env OK", mmcv.__version__, mmdet.__version__, torch.__version__)'
