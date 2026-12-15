#!/usr/bin/env bash
# usage: get_geneval_assets.sh <out_dir>   Downloads the public GenEval assets in the layout GenevalRewardWorker reads.
set -eu; OUT=$1; DL=${DL_DIR:-$WORK/downloads_geneval}; mkdir -p "$OUT/vit_large_patch14_clip_224.openai" "$DL"
[ -d "$DL/mmdetection-3.3.0" ] || { curl -fL -o "$DL/mmdetection-3.3.0.tar.gz" https://github.com/open-mmlab/mmdetection/archive/refs/tags/v3.3.0.tar.gz; tar -xzf "$DL/mmdetection-3.3.0.tar.gz" -C "$DL"; }
mkdir -p "$OUT/mmdetection"; rm -rf "$OUT/mmdetection/configs"; cp -r "$DL/mmdetection-3.3.0/configs" "$OUT/mmdetection/configs"
CK=$OUT/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.pth
[ -s "$CK" ] || curl -fL -o "$CK" https://download.openmmlab.com/mmdetection/v3.0/mask2former/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth
CL=$OUT/vit_large_patch14_clip_224.openai/open_clip_pytorch_model.bin
[ -s "$CL" ] || curl -fL -o "$CL" https://huggingface.co/timm/vit_large_patch14_clip_224.openai/resolve/main/open_clip_pytorch_model.bin
sha256sum "$CK" "$CL" | cut -c1-16
ls "$OUT/mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py"
