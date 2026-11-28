#!/usr/bin/env bash
set -e

cgroup=/sys/fs/cgroup/memory/resnet-test
memory_limit_gib=16 # 保持原 cgroup 配置：1 TiB，并非将上限改为 256 GiB。
# 临时复用历史 Offline / batch 12800 / 50000 条样本配置。
# 历史串行加载峰值 RSS 为 262.95 GiB；当前加载线程仍为 8，实际峰值需复测。
# 不能沿用 500000 条扩展列表：其常驻输入本身已约 280.38 GiB。
batch_size=12800
sample_count=50000
repo_dir=/mnt/sdb2/yxr/K_R_benchmarks/inference

sudo mkdir -p "$cgroup"
echo -1 | sudo tee "$cgroup/memory.memsw.limit_in_bytes" > /dev/null
echo "$((memory_limit_gib * 1073741824))" | sudo tee "$cgroup/memory.limit_in_bytes" > /dev/null
echo 100 | sudo tee "$cgroup/memory.swappiness" > /dev/null
echo 0 | sudo tee "$cgroup/memory.oom_control" > /dev/null
echo 0 | sudo tee "$cgroup/memory.max_usage_in_bytes" "$cgroup/memory.failcnt" > /dev/null

# 只将本脚本及后续子进程加入 cgroup，ResNet 仍以当前用户运行。
echo $$ | sudo tee "$cgroup/cgroup.procs" > /dev/null
awk -F: '$2 == "memory" {print "memory cgroup: " $3}' /proc/self/cgroup

# 独立的临时 LoadGen 配置，仅覆盖样本数，退出时清理。
user_conf=$(mktemp /tmp/resnet-memory-256G.XXXXXX.conf)
trap 'rm -f -- "$user_conf"' EXIT
sed 's/500000/50000/g' "$repo_dir/resnet_memory.conf" > "$user_conf"

export USE_GPU=no

"$repo_dir/.conda/resnet50/bin/python" \
  "$repo_dir/vision/classification_and_detection/python/main.py" \
  --profile resnet50-onnxruntime \
  --model /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/model/resnet50_v1.onnx \
  --dataset-path /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/dataset \
  --dataset-list /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/dataset/val_map.txt \
  --mlperf_conf "$repo_dir/mlperf.conf" \
  --user_conf "$user_conf" \
  --scenario Offline \
  --accuracy \
  --count "$sample_count" \
  --performance-sample-count "$sample_count" \
  --max-batchsize "$batch_size" \
  --threads 1 \
  --cache_dir "$repo_dir/resnet_output/cache" \
  --output "$repo_dir/resnet_output/accuracy"
