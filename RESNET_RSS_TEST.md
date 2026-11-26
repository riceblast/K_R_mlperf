# ResNet50 Offline 峰值 RSS 测试

日期：2026-11-05。全部使用已有模型及原 ImageNet 验证集，不增加数据、不复制输入、不分配占位内存，不修改 Python 推理代码，也不创建或加入测试 cgroup。

以下原始矩阵记录串行加载版本；后续修改了 Python 样本加载函数，8 线程加载的 batch 6,000 复测见文末，未重测其他 batch。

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

## 8 线程样本加载复测

按后续要求，将 `vision/classification_and_detection/python/dataset.py` 的 `load_query_samples()` 改为 `ThreadPoolExecutor(max_workers=8)`：并发调用原有 `get_item()`，使用 `executor.map` 保持请求顺序，并在主线程按样本编号写入字典。函数返回前所有读取完成，读取异常仍向上传播。该函数属于 classification_and_detection 的共享 Dataset 基类；本次仅验证 ResNet/ImageNet 路径。

保持模型、已有数据、batch 6,000、50,000 张、单个推理工作线程和预处理不变，没有增加脚本参数或输出。运行命令仍为：

```bash
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh Offline 6000
```

| 指标 | 历史串行加载 | 8 线程加载复测 |
| --- | ---: | ---: |
| QSL 加载阶段近似耗时 | 27.12 秒 | 14.67 秒 |
| 启动约 30 秒时采样 RSS | 29.11 GiB | 70.30 GiB |
| 完整运行峰值 RSS | 123.26 GiB | 123.41 GiB |
| 完整运行总耗时 | 183.05 秒 | 185.07 秒 |
| Top-1 准确率 | 76.456% | 76.456% |
| 完成样本数 | 50,000 | 50,000 |

退出码为 0，无推理错误，未触发 700 GiB 终止阈值。独立解码并按 `qsl_idx` 比较所有预测，50,000 张的预测与串行版本逐项完全一致；再与标签核对，均正确 38,228 张。存在一条已知的 LoadGen 日志缓冲扩容 warning，保留在原始日志中。

QSL 加载阶段耗时用 `loaded_qsl_set` 到 `generated_query_count` 的事件差近似，两次采用同一计算方法，包含少量查询准备开销。此次历史单次对比中，加载阶段缩短约 45.9%，初期 RSS 增长更早；完整运行总耗时没有改善，不能宣称推理整体加速。机器负载与缓存条件并未受控，因此不作为严格 A/B 性能结论。

本次日志、GNU time 记录、RSS 采样和结果独立保存在 `resnet_output/parallel-load-benchmark/batch-6000/`；对比为 `resnet_output/parallel-load-benchmark/comparison.json`。原始串行矩阵及其日志保留。脚本注释区分新复测值与串行历史值。

## 固定 batch 6,000：推理工作线程 1 与 32

按用户确认的口径，两组都固定 `Offline`、batch 6,000、50,000 张已有图片、`--accuracy` 和 8 个样本加载线程，不要求两组都保持约 128 GiB。两组顺序执行，分别启动全新 Python/ORT 进程，以临时脚本快照仅替换 `--threads` 参数；测试期间正式脚本保持 1。ORT 算子内部线程配置未改变，两个测试均没有使用额外 cgroup。

| 指标 | `--threads 1` | `--threads 32` |
| --- | ---: | ---: |
| 完整运行墙钟时间 | 181.07 秒 | 180.72 秒 |
| 峰值 RSS | 123.40 GiB | 251.08 GiB |
| 完成样本数 | 50,000 | 50,000 |
| Top-1 准确率 | 76.456% | 76.456% |
| 退出码 | 0 | 0 |

独立按样本编号解码核对，两组各有完整的 50,000 条不同样本预测、正确 38,228 张；两组预测逐项完全一致，也与前次 8 线程加载版本一致。没有推理错误。LoadGen 日志缓冲扩容 warning 在两组分别为 1 条和 9 条，原始日志保留。两组均未触发 700 GiB 的终止阈值。

32 个工作线程只节省约 0.35 秒，即约 0.19%，峰值 RSS 却约为原来的 2.03 倍。这是单次相邻运行的对比，不能认为 0.19% 超出了正常波动；没有显示值得启用的加速收益。因此正式运行继续使用 `--threads 1`，未启用 32 线程配置。`--threads` 不属于 LoadGen 配置项，不能简单在 `resnet_memory.conf` 中添加同名字段来控制它。

当前 `--threads` 在 Offline 中控制 QueueRunner 的推理工作线程数，也用于前处理阶段的线程数；实际读入样本的线程池独立固定为 8。`--threads 1` 不表示只使用一个 CPU 核，ORT 算子内部仍是默认多线程。50,000 张图片按 6,000 划分只有 9 个批次，因此 32 个工作线程也没有 32 个批次可以同时处理。

原始记录位于 `resnet_output/threads-benchmark/threads-1/`、`threads-32/`，包括实际运行脚本快照、控制台、GNU time、RSS、预测和 LoadGen 日志；汇总为 `resnet_output/threads-benchmark/comparison.json`。

### Offline.target_qps 的含义

`*.Offline.target_qps` 映射到 LoadGen 的 `offline_expected_qps`，表示预期样本吞吐量；ResNet 中可按图片/秒理解。在性能模式下，本仓库依据约 `1.1 × 最短测试时长（秒）× 预期吞吐量` 估算所需样本量，并与最少样本要求取较大值，然后把样本合并成 Offline 查询。该值不会提高 CPU 速度或增加 QueueRunner 线程。

当前脚本带有 `--accuracy`，LoadGen 会按已加载样本集合形成准确率查询，固定遍历这 50,000 张，因此增大 target_qps 不会加快此次运行。如果将来改为性能模式，增大它可能增加测试工作量及运行时间。相关实现见 `loadgen/test_settings_internal.cc` 的 Offline 配置处理和 `loadgen/loadgen.cc` 的准确率查询生成分支。配置文件已补充注释，保持值 1.0。


## 500000 条重复样本探索（2026-11-25，按用户要求暂停）

扩展列表 `resnet_output/val_map_500000.txt` 经核对为原有 50000 条有效记录重复 10 次，不复制图片。运行脚本补回必填的 `--dataset-path`，保留用户已设置的列表及 count=500000；`resnet_memory.conf` 的 `performance_sample_count_override` 同步为 500000。固定 Offline、accuracy、推理工作线程 1、样本加载线程 8，仅调整最大 batch。

首组 batch 15000 运行约 1105.01 秒后，按用户要求中断。监测到的进程组峰值 RSS 为 **553.33 GiB**，日志中已有 225000 条预测记录；**未完成全部 500000 条，不计作完整运行验证通过**。测量器设置 1 TiB 终止阈值，未触发。已核实并停止该次测试的独立进程组，没有启动后续配置。

LoadGen 日志确认 total/performance/override 均为 500000，准确率查询包含 500000 个样本。50 万份预处理输入本身约 280.38 GiB，batch 15000 的单份连续输入约 8.41 GiB；队列输入及 ORT 中间张量等另占内存。稳定处理后续批次时会复用内存，不会随累计处理条数持续增长。该结果不能与历史仅加载 50000 条的矩阵直接等比例比较。

原始日志、脚本及配置快照、RSS 采样与中断记录：`resnet_output/rss-500k-benchmark/batch-15000/`。600/700/800 GiB 和 1 TiB 的目标配置尚未完成测试；batch 17500 只是下一步探测建议，未运行。


## 100 GB cgroup OOM 验证准备（2026-11-25）

参考 Ligra 的 `scripts/cgroup_run_bfs.sh`，简化更新根目录 `cgroup_run_resnet.sh`：使用 cgroup v1 的独立 `/resnet-test`，内存和 memory+swap 上限均设为 100000000000 字节（十进制 100 GB，内核可能按页对齐），swappiness=0，启用 OOM kill，并重置峰值和 failcnt。只把脚本本身及后续子进程加入分组，随后直接调用 `run_resnet.sh Offline 15000`，保持普通用户运行。主机 SwapTotal=0。

固定加载 500000 条样本的输入数组约 280.38 GiB，因此预期在样本加载阶段触限，不需要等到大 batch 推理。限制对象为 cgroup 计费内存，包含相关缓存和其他开销；不能用进程 RSS 是否先超过 100 GB 判断限制是否生效。应联合核对运行时的 memory cgroup 路径、有效限制值、峰值、failcnt、`memory.oom_control` 的 oom_kill 计数及退出状态。

用户在宿主终端完成 sudo 运行后，已核验本次 **cgroup OOM 验证通过**：

| 核验项 | 实测值 |
| --- | --- |
| 进程 memory cgroup | `/resnet-test` |
| memory 有效上限 | 99,999,997,952 字节 |
| memory+swap 有效上限 | 99,999,997,952 字节 |
| cgroup 内存峰值 | 100,000,047,104 字节（约 100 GB／93.13 GiB） |
| `memory.oom_control` 的 `oom_kill` | 1 |
| `memory.failcnt` | 0 |
| `memory.memsw.failcnt` | 266 |
| 退出码 | 137（日志显示 ResNet Python 被 Killed） |
| swap | 主机为 0；swappiness=0 |
| 结束后的 `cgroup.procs` | 空 |

有效限制经内核按页对齐；记录到的计费峰值比有效限制高 48 KiB。此次计数增加体现在 memory+swap 的 failcnt，不能只看 `memory.failcnt`。分组在测试前不存在，本次 `oom_kill=1` 联合进程归属、退出码及 Killed 日志确认由该分组 OOM 杀死进程。

日志已形成 500000 个样本的加载集合，但尚未生成查询；结合该输入集合约 280.38 GiB 的内存需求，可确认触限发生在样本加载阶段。此处验证的是内存限制及 OOM 功能，不是完整推理成功。

原始日志、退出码、完整 cgroup 计数快照和结论分别保存于 `resnet_output/cgroup-100gb-test/run.log`、`exit_code.txt`、`cgroup-after.json`／`cgroup-after.txt`、`test-status.json`。测试已结束，无剩余测试进程，不再启动其他测试；此前 600 GiB 至 1 TiB 实验继续暂停。

### 参数化及允许 swap 的复测准备

`cgroup_run_resnet.sh` 顶部改为 `memory_limit_gb=100`（十进制 GB，写入接口前乘以 1000000000）和 `batch_size=15000`。根据后续允许积极使用 swap 的要求，保留 swappiness=100，并先将 memory+swap 合计上限放开为 -1，再设置内存上限；OOM kill 仍启用。

已通过 Bash 语法和差异检查。用户自行运行实际复测；运行前主机 SwapTotal 仍为 0，只有启用实际 swap 后才能验证交换行为。新日志目录为 `resnet_output/cgroup-swap-retest/`，其中保存了脚本快照和运行前的 OOM 等计数，以便按差值核验；此前无 swap 的 OOM 验证记录保留。

用户完成复测后核验：内存有效上限为 99,999,997,952 字节，memory+swap 合计上限已放开为 9,223,372,036,854,771,712 字节（内核无限制值），swappiness=100，参数修改生效。cgroup 内存峰值为 100,000,079,872 字节，ResNet 被 Killed，退出码 137；oom_kill 从 1 增至 2，本次新增 1 次。memory.failcnt=271，memory.memsw.failcnt 仍为历史值 266、没有增加。结束后 cgroup.procs 为空。

运行前后系统 SwapTotal 均为 0，当前 `/proc/swaps` 也为空。此次再次验证了内存上限与 OOM 行为，但没有验证实际 swap 换页，也没有完成推理；仅允许 swap 的配置不会自动创建交换空间。日志、前后计数及结论保存在 `resnet_output/cgroup-swap-retest/`，测试已结束，不启动后续任务。

## 固定 500000 样本、1 TiB cgroup 上限的后续测试准备（2026-11-26）

用户恢复测试，要求从 batch 25000 开始，寻找约 600 GiB、800 GiB 和 1 TiB 的配置，固定总样本数 500000。沿用已确认的 GiB/TiB 单位；cgroup 硬上限为 1099511627776 字节（1 TiB）。`cgroup_run_resnet.sh` 顶部对应改为 `memory_limit_gib=1024` 和 `batch_size=25000`，swappiness=100、memory+swap 上限放开。当前主机 SwapTotal=0。

独立测量目录为 `resnet_output/rss-500k-cgroup-1tib/`：`setup_cgroup.sh` 用于用户一次性 sudo 初始化，只委派加入该分组及重置统计的权限，不委派修改内存上限的权限；`measure.py` 逐组记录脚本快照、进程 RSS、cgroup 峰值及 OOM 计数，并核验完整 500000 条预测。只有完成全部样本、无推理错误和 OOM 的配置才算完整运行成功。在该目录创建 `STOP` 文件可让监测器停止自己启动的进程组。

准备阶段已通过脚本语法和差异检查，等待用户完成 cgroup 初始化，尚未启动本轮推理。旧 batch 15000 的 553.33 GiB 结果为中途暂停记录，仍不计作完整运行通过；触及 1 TiB 导致 OOM 的后续配置也不会记作成功完成。

### batch 25000 中途暂停及后续测量口径变更

用户完成初始化后，从 batch 25000 开始实际运行，确认 ResNet 加入 `/resnet-test`，内存硬上限为 1 TiB。固定加载 500000 条样本，运行约 1723.41 秒后按用户要求暂停，最终日志已有 400000 条预测记录（最后一次周期采样为 375000 条），未跑完全部样本。监测峰值 RSS 为 **783.77 GiB**，cgroup 计费峰值 **785.29 GiB**，本次 OOM kill 增量为 0。通过 STOP 文件仅终止本次独立进程组，随后在宿主进程空间确认该组与 cgroup 均无剩余进程。停止后的 `cgroup_empty` 早期快照曾为 false，进程清理完成后的核验结果已单独记录为 true。未启动其他 batch。

回看 30 秒采样日志，首次记录累计完成 100000 条预测的时点约为启动后 720.24 秒：当时 RSS 为 **771.06 GiB**，截至该时已观测峰值为 **783.77 GiB**，与后续观察峰值接近。该记录不是恰好第 100000 条完成瞬间的同步测量，不能据此保证其他 batch 的后续峰值也相同。

用户要求后续实验改为：继续固定加载 500000 条样本，但每组累计完成 100000 条预测即停止，以该阶段的 memory footprint 代替完整运行的最高 RSS；记录停止附近的 RSS 和此前已观测峰值，不再要求全部 500000 条推理完成，也不把这个代理指标称作完整运行峰值。当前保持暂停，STOP 文件保留；恢复前需将独立测量器的停止条件调整为 100000 条完成记录。原始文件位于 `resnet_output/rss-500k-cgroup-1tib/batch-25000/`。

### 恢复测试：batch 50000 与 10 万条停止策略

用户要求从 batch 50000 开始继续调整。新增独立 `measure_100k.py`：固定加载 500000 条样本，每 0.5 秒检查完整预测日志记录，累计完成至少 100000 条后主动停止，仅清理自己启动的进程组并等待退出。按整批返回结果，因此不能整除 100000 的 batch 会在首个超过该数量的批次结束后停止。记录停止附近 RSS 和此前峰值，按这个阶段的代理指标判断；不要求完整推理退出码为 0，也不将主动终止误判为推理失败。仅当预测数量足够、抽取的 100000 条编号唯一且与历史原样本预测一致、无 cgroup OOM、进程清理完成，才标记 footprint 验证通过。1 TiB cgroup 上限和额外 RSS 监测继续生效。

batch **50000** 触发 cgroup OOM，GNU time 退出码 **137**，实际只记录 **50000** 条预测，未达到 100000 条目标。GNU time 峰值 RSS 为 **1022.03 GiB**，cgroup 峰值约 **1024.00 GiB**，OOM kill 从 2 增至 3；因此不能作为有效的 10 万条 footprint 样本，也不能把这个受上限截断的峰值视为其自然需求。运行约 11 分 28 秒。工具对话中断使监测器未写出最终记录，结果已从 GNU time、预测日志和尚未重置的 cgroup 计数恢复，原始文件保存在 `resnet_output/rss-500k-cgroup-1tib/batch-50000/`。

随后下调到 batch **35000**，在同一硬限制下测试。新测量器采用独立后台会话并将输出写入 `driver-35000.log`，以便界面中断后仍能自动记录和停止；仍可通过目录中的 STOP 文件停止。此组在 3 批、105000 条预测后主动停止，checkpoint 约在启动后 **827.69 秒**：当时 RSS **875.64 GiB**，此前峰值 **876.83 GiB**，cgroup 计费峰值 **878.52 GiB**，无 OOM。抽取前 100000 条预测，编号唯一且逐条与原样本预测一致。释放大量内存超过早期监测器的 10 秒清理等待，因此初次 cgroup_empty 为 false；后续在宿主确认分组清空并补记 footprint_validated=true，未将其记为完整 500000 条推理通过。

修正了测量器对 LoadGen 最后一条 JSON 记录没有换行时的计数方式，避免恰好完成 100000 条时少计 1 条；已用 100000 条完整记录、续写和不完整 JSON 的场景验证。后续采用修正版。接着上调 batch **45000**，累计完成 **135000** 条时主动停止：checkpoint **1017.07 秒**，当时 RSS **1012.03 GiB**，此前峰值 **1012.45 GiB**，cgroup 计费峰值 **1014.41 GiB**，本次 OOM 增量为 0。前 100000 条预测编号唯一且与历史结果逐项一致。1 TiB 限制始终有效，未运行满 500000 条。

batch 45000 的大内存释放超过 45 秒，初始清理快照为非空；随后在宿主确认分组清空并标记 footprint_validated=true。为减少这种提前取样，后续清理等待上限增加到 180 秒，等待期间不再执行推理，也不改变 checkpoint 指标。接着测试 batch **16667**，预计完成 6 批、100002 条后停止，用于补齐约 600 GiB 档位。

另外回溯核验 batch 25000 的前 100000 条预测，编号唯一且逐项与原样本结果一致；其首次到达 10 万条的 30 秒采样点 RSS 为 771.06 GiB、此前峰值为 783.77 GiB，无 OOM，可作为约 800 GiB 档位的历史代理结果。它仍然不是完整 500000 条运行通过的结果，也不是精确同步到第 100000 条的测量。

### 本轮最终结果：约 600 GiB、800 GiB、1 TiB

batch **16667** 在完成 **100002** 条时主动停止，checkpoint **657.75 秒**：当时 RSS **581.03 GiB**，此前峰值 **582.62 GiB**，cgroup 峰值 **583.76 GiB**，OOM 增量为 0。前 100000 条预测编号唯一且与原样本预测一致，进程清理完成，footprint_validated=true。

下表均固定加载 500000 条样本、Offline、推理工作线程 1、加载线程 8；有效结果以累计完成至少 100000 条预测附近的 footprint 为准，不再运行满 500000 条。这里的阶段峰值是代理指标，不能保证更长运行的自然最高 RSS。停止时按整批返回，因此实际完成数量可能超过 100000。

| batch | 完成记录数／采样口径 | 停止附近 RSS（GiB） | 此前峰值代理（GiB） | 本次 OOM 增量 | 结论 |
| ---: | --- | ---: | ---: | ---: | --- |
| 16667 | 100002，自动停止 | 581.03 | **582.62** | 0 | 约 600 GiB 档位 |
| 25000 | 100000，历史 30 秒采样回溯 | 771.06 | **783.77** | 0 | 约 800 GiB 档位 |
| 35000 | 105000，自动停止 | 875.64 | **876.83** | 0 | 中间探测配置 |
| 45000 | 135000，自动停止 | 1012.03 | **1012.45** | 0 | 接近 1 TiB，低于上限 |
| 50000 | 仅 50000，未达到停止目标 | — | 无有效代理；被杀前 RSS 峰值 1022.03 | 1 | 1 TiB cgroup 下 OOM，不推荐 |

cgroup 硬上限始终为 **1099511627776 字节（1 TiB）**，主机无 swap。此组测试未修改 ResNet 模型或推理计算代码，只改变实际 batch；控制与采样逻辑保留在独立测量器中。`run_resnet.sh` 及 `cgroup_run_resnet.sh` 注释已记录三档结果，cgroup 脚本当前默认 batch=16667。直接运行这两个工作负载脚本仍会尝试完成全部 500000 条；只有独立测量器负责在 10 万条附近提前停止，本轮没有验证 batch 45000 可在此限额下跑完全部样本。

原始文件位于 `resnet_output/rss-500k-cgroup-1tib/batch-<batch>/`，汇总为同目录的 `summary.json`。本轮已经结束，所有测试进程已清理，无后续测试运行。
