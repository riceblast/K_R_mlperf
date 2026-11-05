# ResNet50 Offline 峰值 RSS 测试

日期：2026-11-05。全部使用已有模型及原 ImageNet 验证集，不增加数据、不复制输入、不分配占位内存，不修改 Python 推理代码，也不创建或加入测试 cgroup。

## 运行配置

```bash
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh Offline 6000
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh Offline 12800
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh Offline 50000
```

两个位置参数分别为 scenario 和最大 batch size，默认 `Offline`、`16`。脚本保持直接调用 Python 的形式，仅增加参数与实测注释，没有附加输出、选项解析或监控逻辑。

所有测试固定：

- 模型：已有 `resnet50_v1.onnx`，ONNX Runtime 1.20.1，CPU，float32。
- 样本数：50,000，准确率模式 `--accuracy`。
- `--threads 1`：一个推理工作线程，便于比较 batch；ORT 算子内部线程仍使用默认设置。
- `--performance-sample-count 50000`；专用 `resnet_memory.conf` 同时覆盖 `performance_sample_count_override=50000`，解除原配置的 1,024 张分组上限。
- 运行目录、模型、数据、预处理缓存和输出路径均使用绝对路径；原有 cgroup 脚本及其配置未修改。
- 机器为 48 个逻辑 CPU 的 Xeon Gold 5220R，物理内存约 1.45 TiB。

## 测量与终止保护

各配置串行执行，每次启动新的 Python/ORT 实例。GNU `/usr/bin/time -v` 记录完整运行的 Maximum resident set size，kbytes 按 1024 字节换算为 GiB。测量的是进程 RSS，而不是虚拟地址空间、cgroup 计费内存或系统总内存。

独立测量器每约 50 ms 检查本次进程树的 RSS 与 VmHWM；启动时使用独立进程组。超过 700 GiB 时仅向该组发送 SIGINT，随后必要时发送 SIGTERM/SIGKILL，不使用名称匹配或全局杀进程命令。本次所有配置均未触发阈值，最高峰值为 539.64 GiB。该保护位于 `resnet_output/rss-benchmark/measure.py` 中，未加入简化的 `run_resnet.sh`。

核对了现有会话的 memory controller 祖先节点，均未设置有限内存上限；测试没有使用 `resnet-test` cgroup。

## 实测结果

| scenario | 最大 batch size | 峰值 RSS（GiB） | 运行结果 |
| --- | ---: | ---: | --- |
| Offline | 6,000 | 123.26 | 正常完成 |
| Offline | 6,200 | 152.83 | 正常完成 |
| Offline | 6,400 | 156.72 | 正常完成 |
| Offline | 6,500 | 158.66 | 正常完成 |
| Offline | 8,192 | 172.12 | 正常完成 |
| Offline | 12,800 | 262.95 | 正常完成 |
| Offline | 25,000 | 460.27 | 正常完成 |
| Offline | 32,768 | 309.33 | 正常完成 |
| Offline | 48,000 | 315.57 | 正常完成 |
| Offline | 50,000 | 539.64 | 正常完成 |

上述每个配置的退出码均为 0，并独立解码核对全部 50,000 条不同样本的预测，均正确 38,228 条，Top-1 准确率 76.456%。没有推理错误。LoadGen 日志存在缓冲区扩容 warning；batch 50,000 另有两条日志槽 CAS 重试 warning，相关源码在 `loadgen/logging.cc` 的 `TlsLogger::Log` 中，失败后继续重试。全部原始 warning 保留，此处不作为正式 MLPerf 性能结果。

这些是目标量级附近的配置，不是精确可指定的内存大小：

- **128 GiB 附近：** batch 6,000 实测 123.26 GiB；下一已测试的 batch 6,200 就升至 152.83 GiB。未精确命中 128 GiB。如果要求超过 128 GiB，可用已验证的 6,200，但会明显超出目标。
- **256 GiB 附近：** batch 12,800 实测 262.95 GiB。
- **达到 512 GiB 以上：** batch 50,000 实测 539.64 GiB；未精确命中 512 GiB。

峰值不随 batch size 单调增加。例如 25,000 的峰值高于 32,768，48,000 又显著低于 50,000。整批与尾批的拆分、ORT 分配和复用行为均可能影响峰值，不能简单插值保证某个 batch 的内存占用。本次没有额外分析各跳变的具体内核分配路径。

## 3 TB 外推

以 50,000 张单批的完整运行结果为基准：峰值 RSS 为 **579,429,998,592 字节，即 539.636238 GiB**。仅作等比例量级估算：

```text
3 TB（十进制，3×10^12 字节）：
batch ≈ 50000 × 3×10^12 / 579429998592 ≈ 258875，约 26 万。

3 TiB（3×2^40 字节）：
batch ≈ 50000 × 3×2^40 / 579429998592 ≈ 284636，约 28.5 万。
```

没有测试这些 batch。已观测到的跳变说明该估计只能作为量级参考，不能保证真正的 3 TB 峰值。当前准确率模式和数据集仅有 50,000 个样本，直接把 `--max-batchsize` 设置为 259,000 或 285,000，实际 batch 仍最多 50,000，不会达到外推内存量。形成更大实际 batch 需要另外改变请求/输入构造，本次没有这样做；当前主机的物理内存也不足 3 TB。

## 原始记录

`resnet_output/rss-benchmark/batch-<数值>/` 保存每次的控制台日志、GNU time 记录、采样信息、预测与 LoadGen 日志、`measurement.json`。汇总为 `resnet_output/rss-benchmark/summary.json`。

探索时还运行过 batch 5,000：模型已完成，峰值约 112.61 GiB，但当时更新脚本注释干扰了运行中 Bash 的读取，导致模型返回后脚本误读并退出 127，因此不计入上表成功验收。之后固定脚本直到所有测试完成，再统一更新注释。
