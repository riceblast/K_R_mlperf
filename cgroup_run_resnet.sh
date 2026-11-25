#!/usr/bin/env bash
set -e

cgroup=/sys/fs/cgroup/memory/resnet-test
memory_limit_gb=100 # GB 为十进制，1 GB = 1000000000 字节。
batch_size=15000

sudo mkdir -p "$cgroup"
echo -1 | sudo tee "$cgroup/memory.memsw.limit_in_bytes" > /dev/null
echo "$((memory_limit_gb * 1000000000))" | sudo tee "$cgroup/memory.limit_in_bytes" > /dev/null
echo 100 | sudo tee "$cgroup/memory.swappiness" > /dev/null
echo 0 | sudo tee "$cgroup/memory.oom_control" > /dev/null
echo 0 | sudo tee "$cgroup/memory.max_usage_in_bytes" "$cgroup/memory.failcnt" > /dev/null

# 只将本脚本及后续子进程加入 cgroup，ResNet 仍以当前用户运行。
echo $$ | sudo tee "$cgroup/cgroup.procs" > /dev/null
awk -F: '$2 == "memory" {print "memory cgroup: " $3}' /proc/self/cgroup

exec bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh Offline "$batch_size"
