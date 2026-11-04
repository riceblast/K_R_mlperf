#!/usr/bin/env bash
set -e

export USE_GPU=no

/mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50/bin/python \
  /mnt/sdb2/yxr/K_R_benchmarks/inference/vision/classification_and_detection/python/main.py \
  --profile resnet50-onnxruntime \
  --model /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/model/resnet50_v1.onnx \
  --dataset-path /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/dataset \
  --mlperf_conf /mnt/sdb2/yxr/K_R_benchmarks/inference/mlperf.conf \
  --user_conf /mnt/sdb2/yxr/K_R_benchmarks/inference/vision/classification_and_detection/user.conf \
  --scenario SingleStream \
  --accuracy \
  --count 50000 \
  --max-batchsize 1 \
  --threads 4 \
  --cache_dir /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/cache \
  --output /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/accuracy
