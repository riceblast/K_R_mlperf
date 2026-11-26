#!/usr/bin/env bash
set -e

# 用法：bash run_resnet.sh [scenario，默认 Offline] [batch size，默认 16]
# 当前固定使用扩展列表的 500000 条样本、一个推理工作线程；本脚本不设置 cgroup。
# 样本加载独立使用 8 个线程，不改变推理工作线程数或 batch 划分。
# 8线程加载复测 Offline/batch 6000：峰值 123.41 GiB，加载约 14.67 秒。
# 50000 张预测与串行版本逐样本完全一致，Top-1 76.456%。
# 同 batch 6000 对比：threads=1 为 181.07秒/123.40GiB，32 为 180.72秒/251.08GiB。
# 32工作线程仅快约0.19%，内存约翻倍，未见有效加速，保持 --threads 1。
# 以下为修改前串行加载的历史峰值 RSS（2026-11-05，GiB=2^30 字节）：
# Offline / batch 6000：123.26 GiB（接近 128；未精确命中）。
# Offline / batch 6200：152.83 GiB；6400：156.72 GiB；6500：158.66 GiB。
# Offline / batch 8192：172.12 GiB。
# Offline / batch 12800：262.95 GiB（接近 256）。
# Offline / batch 25000：460.27 GiB；32768：309.33 GiB。
# Offline / batch 48000：315.57 GiB；50000：539.64 GiB（达到 512 以上）。
# 上述配置均完成全部 50000 张，Top-1 76.456%；RSS 不随 batch 单调增加。
# 本次独立测量器在 RSS 超过 700 GiB 时终止对应进程组，实际均未触发。
# 3 TB（十进制）粗估 batch 约 259000；3 TiB 约 285000，均未实测。
# 外推按 batch 50000 的单批峰值等比例计算，内存跳变使其仅具量级参考意义。
# 上述历史测试实际 batch <= 50000；当前扩展列表使实际 batch 上限变为 500000。
# 完整记录：RESNET_RSS_TEST.md；本脚本只运行推理，不附加内存监控或输出。
# 2026-11-26：固定50万条，完成至少10万条时的阶段峰值RSS代理（非全程峰值）：
# batch 16667：582.62 GiB；25000：783.77 GiB（回溯采样）；45000：1012.45 GiB。
# batch 50000在1 TiB cgroup限制下OOM，仅完成50000条，不能作为有效代理结果。
# 提前停止由独立测量器控制；本脚本自身仍按50万条完整运行。
export USE_GPU=no

/mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50/bin/python \
  /mnt/sdb2/yxr/K_R_benchmarks/inference/vision/classification_and_detection/python/main.py \
  --profile resnet50-onnxruntime \
  --model /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/model/resnet50_v1.onnx \
  --dataset-path /mnt/sdb2/yxr/K_R_benchmarks/resnet_data/dataset \
  --dataset-list /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/val_map_500000.txt \
  --mlperf_conf /mnt/sdb2/yxr/K_R_benchmarks/inference/mlperf.conf \
  --user_conf /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_memory.conf \
  --scenario "${1:-Offline}" \
  --accuracy \
  --count 500000 \
  --performance-sample-count 500000 \
  --max-batchsize "${2:-16}" \
  --threads 1 \
  --cache_dir /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/cache \
  --output /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/accuracy
