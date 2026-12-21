#!/usr/bin/env bash
# usage: prepare_data.sh   (needs WORK). Downloads the models and data the VL and text configs use into $WORK/rw/{models,data}.
set -eu; M=$WORK/rw/models; D=$WORK/rw/data; mkdir -p $M $D/orsta/train $D/geoqa_small
for m in Qwen2.5-VL-3B-Instruct Qwen2-VL-2B-Instruct Qwen3-VL-2B-Instruct Qwen2.5-0.5B-Instruct; do [ -d $M/$m ] || hf download Qwen/$m --local-dir $M/$m; done
[ -f $D/orsta/train/train_math_mmmath_3539.parquet ] || hf download --repo-type dataset One-RL-to-See-Them-All/Orsta-Data-47k train/train_math_mmmath_3539.parquet --local-dir $D/orsta
[ -d $D/geo3k_imgurl_processed ] || hf download --repo-type dataset VeraIsHere/geo3k_imgurl_processed --local-dir $D/geo3k_imgurl_processed
[ -f $D/geoqa_small/train.parquet ] || { hf download --repo-type dataset leonardPKU/GEOQA_R1V_Train_8K --local-dir $WORK/geoqa_full
  python -c "import pyarrow.parquet as pq,sys; pq.write_table(pq.read_table(sys.argv[1]).slice(0,16), sys.argv[2])" $WORK/geoqa_full/data/train-00000-of-00001.parquet $D/geoqa_small/train.parquet; }
ls -la $M $D
