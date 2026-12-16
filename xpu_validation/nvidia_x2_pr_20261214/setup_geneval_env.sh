#!/usr/bin/env bash
# usage: setup_geneval_env.sh <base_venv> <geneval_venv>
# Creates <geneval_venv> on top of <base_venv> (a .pth file points at the base site-packages) and installs the GenEval
# reward packages there, without changing torch, numpy or vllm in the base venv. Same versions as the XPU run.
# Optional: CUDA_HOME=<toolkit> to build mmcv with a CUDA compiler whose major version matches torch.version.cuda.
set -eu; BASE=$(cd "$1" && pwd); GV=$2; DL=${DL_DIR:-$WORK/downloads_geneval}; mkdir -p "$DL"
BPY=$BASE/bin/python
BSP=$($BPY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
$BPY -m venv --without-pip "$GV"
GSP=$("$GV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir('$BSP')" > "$GSP/zz_base.pth"
# console scripts of the base venv (ray, ...), re-pointed at the GenEval python, so `ray start` never falls back to a
# system install and its workers see the GenEval packages
for f in "$BASE"/bin/*; do n=$(basename "$f"); [ -e "$GV/bin/$n" ] && continue
  head -c 2 "$f" 2>/dev/null | grep -q '#!' && head -1 "$f" | grep -q python || continue
  { echo "#!$GV/bin/python"; tail -n +2 "$f"; } > "$GV/bin/$n"; chmod +x "$GV/bin/$n"; done
PY=$GV/bin/python
$PY -m pip --version || { echo "no pip reachable from $GV; install pip in the base venv or use: uv pip install --python $PY ..."; exit 1; }
"$GV/bin/ray" --version
C=$DL/constraints_$(basename "$GV").txt
$BPY -m pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio|numpy|triton|vllm|vllm-omni|transformers|diffusers|pillow|ray)==' > "$C"
cat "$C"
SCI="scipy scikit-learn"
[ "$($BPY -c 'import numpy; print(numpy.__version__.split(".")[0])')" = 1 ] && SCI='scipy<1.15 scikit-learn<1.6'
$PY -m pip install -c "$C" mmengine==0.10.7 open_clip_torch==4.2.2 clip-benchmark==1.7.0 \
    $SCI pycocotools shapely terminaltables matplotlib six tqdm ftfy regex
# mmcv 2.1.0 from source with ops, in a fresh copy per venv; setup.py hardcodes c++14/17, newer torch headers need
# c++20 (same patch as on XPU)
[ -s "$DL/mmcv-2.1.0.tar.gz" ] || curl -fL -o "$DL/mmcv-2.1.0.tar.gz" https://github.com/open-mmlab/mmcv/archive/refs/tags/v2.1.0.tar.gz
SRC=$DL/mmcv-src-$(basename "$GV"); rm -rf "$SRC"; mkdir -p "$SRC"; tar -xzf "$DL/mmcv-2.1.0.tar.gz" -C "$SRC" --strip-components=1
sed -i -e 's/-std=c++14/-std=c++20/g' -e 's/-std=c++17/-std=c++20/g' "$SRC/setup.py"
if [ -n "${CUDA_HOME:-}" ]; then
  export PATH=$CUDA_HOME/bin:$PATH
  T=$CUDA_HOME/targets/x86_64-linux
  [ -d "$T/include" ] && export CPATH=$T/include${CPATH:+:$CPATH} LIBRARY_PATH=$T/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
fi
echo "torch CUDA: $($PY -c 'import torch; print(torch.version.cuda)') | nvcc: $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' || echo none)"
L=$DL/mmcv_build_$(basename "$GV").log
( cd "$SRC" && MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-16} \
    $PY -m pip install -c "$C" --no-build-isolation -v . ) > "$L" 2>&1 \
    || { echo "mmcv build failed, see $L"; tail -30 "$L"; exit 1; }
$PY -m pip install -c "$C" mmdet==3.3.0
$PY -c 'import mmcv, mmdet, mmengine, open_clip, clip_benchmark, torch; from mmcv.ops import nms; print("geneval env OK", mmcv.__version__, mmdet.__version__, torch.__version__)'
