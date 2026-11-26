#!/usr/bin/env bash
set -e

cgroup=/sys/fs/cgroup/memory/resnet-test
memory_limit_gib=1024 # 本轮沿用 GiB/TiB 口径，1024 GiB = 1 TiB。
# 内存参考（2026-11-26）：Offline，加载50万条（原5万条重复10次），推理线程1、加载线程8。
# 1 TiB cgroup、无swap；累计至少10万条后停止，以下为阶段峰值RSS代理，非全程峰值：
# batch 16667: 582.62 GiB；25000: 783.77 GiB（历史采样）；35000: 876.83 GiB；45000: 1012.45 GiB。
# 45000按整批完成13.5万条；50000仅完成5万条即OOM，1022.03 GiB峰值受限额截断。
# 常驻输入约280.38 GiB，RSS随batch非线性；3 TB未测试，不能直接等比例保证。
# 本脚本仍完整运行50万条；提前停止由独立测量器控制。详情：RESNET_RSS_TEST.md。
batch_size=16667

sudo mkdir -p "$cgroup"
echo -1 | sudo tee "$cgroup/memory.memsw.limit_in_bytes" > /dev/null
echo "$((memory_limit_gib * 1073741824))" | sudo tee "$cgroup/memory.limit_in_bytes" > /dev/null
echo 100 | sudo tee "$cgroup/memory.swappiness" > /dev/null
echo 0 | sudo tee "$cgroup/memory.oom_control" > /dev/null
echo 0 | sudo tee "$cgroup/memory.max_usage_in_bytes" "$cgroup/memory.failcnt" > /dev/null

# 只将本脚本及后续子进程加入 cgroup，ResNet 仍以当前用户运行。
echo $$ | sudo tee "$cgroup/cgroup.procs" > /dev/null
awk -F: '$2 == "memory" {print "memory cgroup: " $3}' /proc/self/cgroup

exec bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh Offline "$batch_size"
