#!/usr/bin/env bash
set -e

cgroup=/sys/fs/cgroup/memory/resnet-test
memory_limit=500M
count=500

sudo mkdir -p "$cgroup"
echo "$memory_limit" | sudo tee "$cgroup/memory.limit_in_bytes" > /dev/null
echo 100 | sudo tee "$cgroup/memory.swappiness" > /dev/null
echo 0 | sudo tee "$cgroup/memory.max_usage_in_bytes" "$cgroup/memory.failcnt" > /dev/null

# 只将当前脚本及其子进程加入 cgroup，Python 仍以当前用户运行。
echo $$ | sudo tee "$cgroup/cgroup.procs" > /dev/null
awk -F: '$2 == "memory" {print "memory cgroup: " $3}' /proc/self/cgroup
echo "Memory limit: $memory_limit; swappiness: 100; images: $count"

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
  --count "$count" \
  --max-batchsize 1 \
  --threads 4 \
  --cache_dir /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/cache \
  --output /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/cgroup_accuracy

# for metric in memory.limit_in_bytes memory.memsw.limit_in_bytes memory.swappiness memory.max_usage_in_bytes memory.failcnt; do
#   echo "$metric: $(cat "$cgroup/$metric")"
# done
# awk '$1 == "total_rss" || $1 == "total_cache" || $1 == "total_swap"' "$cgroup/memory.stat"
