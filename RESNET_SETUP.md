# ResNet50 环境配置与运行记录

配置日期：2026-11-04。使用当前 inference 仓库的 Python 参考实现，通过 ONNX Runtime 在 CPU 上运行 ResNet50。

## 路径与环境

- 仓库：`/mnt/sdb2/yxr/K_R_benchmarks/inference`
- 仓库提交：`379ee5345a25ee123fd5faec33285b6e8be0dadf`
- 已有 Miniconda：`/mnt/sdb4/yxr/install/miniconda3`
- 新建独立环境：`/mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50`
- 模型：`/mnt/sdb2/yxr/K_R_benchmarks/resnet_data/model/resnet50_v1.onnx`
- 验证集：`/mnt/sdb2/yxr/K_R_benchmarks/resnet_data/dataset`
- 标签：验证集目录中的 `val_map.txt`，与同目录 50,000 张 JPEG 图片配套。
- 运行入口：`vision/classification_and_detection/python/main.py`
- 机器：x86_64，Intel Xeon Gold 5220R，48 个逻辑 CPU。

## 1. 使用已有 Miniconda 创建环境

```bash
cd /mnt/sdb2/yxr/K_R_benchmarks/inference

CONDA_PKGS_DIRS=/mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/pkgs \
  /mnt/sdb4/yxr/install/miniconda3/bin/conda create --copy -y \
  -p /mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50 \
  python=3.10 pip
```

实际安装 Python 3.10.22。环境与 Conda 下载缓存放在当前仓库中，不向 base 环境安装推理依赖。创建过程需要网络；本次执行时已通过沙箱外执行授权完成下载。

后续命令直接使用环境中的 Python 绝对路径，不需要先激活环境。如需交互使用：

```bash
source /mnt/sdb4/yxr/install/miniconda3/etc/profile.d/conda.sh
conda activate /mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50
```

## 2. 安装 Python 依赖

```bash
/mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50/bin/python \
  -m pip install --no-cache-dir \
  -r /mnt/sdb2/yxr/K_R_benchmarks/inference/requirements-resnet.txt
```

直接依赖固定如下：

| 依赖 | 版本 | 用途 |
| --- | --- | --- |
| numpy | 1.26.4 | 图片张量与后处理 |
| onnxruntime | 1.20.1 | CPU ONNX 推理 |
| opencv-python-headless | 4.10.0.84 | 图片解码、缩放及裁剪，无需图形界面 |
| pycocotools | 2.0.8 | 原始 main.py 同时导入检测数据集模块，需要此依赖 |
| pybind11 | 2.11.1 | 与仓库 loadgen/pyproject.toml 的构建要求一致 |
| setuptools | 75.8.0 | 构建 LoadGen |
| wheel | 0.45.1 | 构建安装包 |

## 3. 编译安装当前仓库的 LoadGen

系统已有 `/usr/bin/g++` 9.5.0，无需另装编译器。使用仓库源码构建，保持 LoadGen 与本仓库版本一致：

```bash
CFLAGS="-std=c++14" \
  /mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50/bin/python \
  -m pip install --no-cache-dir --no-build-isolation --no-deps \
  /mnt/sdb2/yxr/K_R_benchmarks/inference/loadgen

/mnt/sdb2/yxr/K_R_benchmarks/inference/.conda/resnet50/bin/python -m pip check
```

实际安装的 LoadGen 包为 `mlcommons_loadgen==4.1`，Python 导入名为 `mlperf_loadgen`。本次采用 CPU ONNX 路径。

## 4. 运行小规模验证

本节记录首次配置时的 100 张图片验证。脚本后续已改为 Offline 内存规模测试，当前用法与峰值结果见文末第 7 节。

```bash
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh
```

`run_resnet.sh` 仅设置 CPU 后端并调用仓库入口；`set -e` 让命令失败时退出。脚本使用绝对路径，可从任意工作目录执行。推理异常的内部行为由原始参考实现决定。

参数说明：

- `USE_GPU=no`：明确选择 CPUExecutionProvider，避免参考实现尝试 CUDA。
- `--profile resnet50-onnxruntime`：使用该模型配套的 ImageNet 预处理和分类输出后处理。
- `--accuracy --count 100`：只验证标签文件中的前 100 张图片，实际执行模型推理并计算准确率。
- `--scenario SingleStream --max-batchsize 1`：每次推理一张图片；参考实现会先额外预热 5 次。
- `--threads 4`：参考实现的数据预处理线程数；SingleStream 的推理由调用线程逐项提交，该参数不限制 ONNX Runtime 内部的计算线程数。
- `--mlperf_conf`、`--user_conf`：显式指定仓库配置文件，避免依赖启动目录。
- `--cache_dir`：预处理缓存存放在 `resnet_output/cache`。
- `--output`：结果存放在 `resnet_output/accuracy`。

重复运行会复用预处理缓存，覆盖相同目录中的结果。需要改变验证数量时，直接修改脚本中的 `--count 100`；去掉该参数会使用全部 50,000 张图片。

结果文件包括 `results.json`、`mlperf_log_accuracy.json`、`mlperf_log_summary.txt` 与 `mlperf_log_detail.txt`。本次是小样本功能与准确率验证，不作为正式 MLPerf 性能结果。

## 5. 实测结果

已执行 `bash /mnt/sdb2/yxr/K_R_benchmarks/inference/run_resnet.sh`，启动目录为 `/tmp`，退出码 **0**。依赖检查 `pip check` 通过。

| 项目 | 实测结果 |
| --- | --- |
| 推理后端 | ONNX Runtime 1.20.1，CPUExecutionProvider |
| 模型输入 | `input_tensor:0`，float32，`N × 3 × 224 × 224` |
| 使用输出 | `ArgMax:0`，模型还提供 `softmax_tensor:0`（1001 类） |
| LoadGen | 4.1，从当前仓库编译 |
| 验证图片数 | 100 |
| 正确分类数 | 80 |
| Top-1 准确率 | **80.000%** |
| 参考实现报告的运行时间 | 1.094 秒，不含环境安装、模型初始化和预热等完整过程 |
| 平均单次推理时间 | 约 10.34 毫秒 |
| 日志检查 | 无 warning，无 error |

控制台结果：

```text
TestScenario.SingleStream qps=91.38, mean=0.0103, time=1.094, acc=80.000%, queries=100
```

额外独立读取 `mlperf_log_accuracy.json` 的预测并与 `val_map.txt` 比较，确认有 100 条不同图片的预测、其中 80 条正确，与 `results.json` 一致。该准确率只针对前 100 张图片。

本次完整 Python 包版本快照保存在 `resnet_output/environment-pip-freeze.txt`，包含间接依赖；直接依赖的安装清单为仓库根目录的 `requirements-resnet.txt`。`.conda/`、`resnet_output/` 与 LoadGen 构建产物已加入忽略规则。

## 6. cgroup 内存限制（2026-11-05，1,000 张图片基础验证通过）

新增 `cgroup_run_resnet.sh`，使用本机 cgroup v1 的独立组 `/sys/fs/cgroup/memory/resnet-test`，不改动原来的 `run_resnet.sh`。脚本仅创建组、配置内存限制与 swappiness、将当前脚本进程加入组、运行 Python 并输出内存统计。sudo 只用于 cgroup 配置，Python 仍以调用脚本的用户运行。

```bash
# 小规模验证
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/cgroup_run_resnet.sh 1000

# 默认测试 50,000 张图片
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/cgroup_run_resnet.sh
```

第一个位置参数为图片数量，默认 50,000。脚本中的 `memory_limit=1G` 表示 1 GiB 内存限制；`memory.swappiness=100` 允许积极使用系统已有 swap，不额外限制 memory+swap 总量。最终结果存入 `resnet_output/cgroup_accuracy`，复用原来的预处理缓存。脚本打印组归属、内存与 memory+swap 上限、swappiness、峰值、触限计数及 RSS/cache/swap 统计；同组测试应串行运行。修改内存上限时直接修改 `memory_limit`，例如 `512M` 或 `2G`。

初选限额依据：先在不增加 cgroup 限制的情况下，以同样的模型、SingleStream、batch size 1、4 个预处理线程运行 1,000 张图片，使用 `/usr/bin/time -v` 记录：

| 项目 | 基线实测 |
| --- | --- |
| 退出码 | 0 |
| 图片数 | 1,000 |
| 正确分类数 / Top-1 准确率 | 775 / 77.5% |
| 最大 RSS | 807,888 KiB，约 789 MiB |
| 总墙钟时间 | 17.52 秒 |
| LoadGen warning / error | 0 / 0 |

日志保存在 `resnet_output/cgroup-test/unrestricted.log`、`unrestricted.time`，基线结果保存在 `resnet_output/cgroup-test/unrestricted_accuracy`。RSS 不等于 cgroup 计费内存，后者还包括计入该组的文件缓存等，因此另外进行了实际受限运行验证。

用户在自己的终端完成 sudo 认证并运行以下命令，助手随后核对落盘日志、结果文件和 cgroup 控制文件：

```bash
bash /mnt/sdb2/yxr/K_R_benchmarks/inference/cgroup_run_resnet.sh 1000 2>&1 |
  tee /mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/cgroup-test/limited.log
```

| 验收项 | 受限运行实测 |
| --- | --- |
| 脚本报告的 memory cgroup | `/resnet-test`；Python 是入组后启动的子进程，继承该组 |
| 实际 `memory.limit_in_bytes` | 1,073,741,824 字节，即 1 GiB |
| 实际层级有效内存上限 | `hierarchical_memory_limit=1073741824` |
| `memory.memsw.limit_in_bytes` | 9,223,372,036,854,771,712，表示未另设有限的 memory+swap 总量上限 |
| `memory.swappiness` | 100 |
| `memory.max_usage_in_bytes` | 790,511,616 字节，约 753.89 MiB |
| `memory.failcnt` | 0，未触及内存上限 |
| `memory.oom_control` 中的 `oom_kill` | 0 |
| 完成图片数 | 1,000 |
| 正确分类数 / Top-1 准确率 | 775 / 77.5%，与基线一致 |
| 参考实现报告的运行时间 | 47.266 秒 |
| LoadGen warning / error | 0 / 0 |
| 结果文件所属用户 | UID 1003（yxr），Python 未以 root 运行 |

受限运行完成后已执行脚本尾部的统计命令，说明 Python 命令成功返回。独立解码 `mlperf_log_accuracy.json`，确认包含全部 1,000 张不同图片的预测，其中 775 条与标签一致，与 `results.json` 相符。

结论：基础验证通过，已确认组归属、实际内存上限、非零峰值统计和 ResNet 正常完成。此次未触及上限，也没有证明发生换页或内存回收；未执行超限/OOM 压力测试。前后运行环境和负载未受控，不能仅凭时间差认定 cgroup 导致性能下降。默认 50,000 张图片尚未在此限额下完成验证。

脚本末尾的 `total_rss`、`total_cache`、`total_swap` 是 Python 退出后的当前值，可能很小，不能据此判断运行峰值；本次 `total_swap=0` 也只表示取样时的 swap 使用量为 0。运行峰值应查看 `memory.max_usage_in_bytes`。运行结束后核对 `cgroup.procs` 为空，组中没有遗留进程；保留该组和统计供查看，下次运行会重置峰值与触限计数。

脚本已通过 `bash -n`，改动已通过 `git diff --check`。

## 7. Offline 与大 batch 内存测试（2026-11-05）

`run_resnet.sh` 现接受 scenario 和 batch size 两个位置参数，例如 `bash run_resnet.sh Offline 12800`；默认 `Offline`、`16`。固定使用 50,000 张已有验证图片和一个推理工作线程，通过专用 `resnet_memory.conf` 将实际加载集合提高到 50,000，不涉及 cgroup。实测配置及峰值 RSS 已写入脚本注释。

接近 128 GiB 的 batch 6,000 实测 123.26 GiB；接近 256 GiB 的 batch 12,800 实测 262.95 GiB；batch 50,000 实测 539.64 GiB，达到 512 GiB 以上。峰值有明显跳变，未精确命中三个目标值；全部测试低于 700 GiB。完整结果、日志位置和 3 TB 推算见 [RESNET_RSS_TEST.md](RESNET_RSS_TEST.md)。

后续将共享 Dataset 的样本加载改为独立的 8 线程池，保持单个推理工作线程不变。batch 6,000 完整复测通过，50,000 张预测与串行版本逐项一致，峰值 RSS 123.41 GiB；加载阶段约 14.67 秒，历史串行记录约 27.12 秒。总运行时间本次为 185.07 秒，历史为 183.05 秒，并未观察到整体加速。完整对比见上述报告末节，其余 batch 尚未按并行加载版本重测。

另按固定 batch 6,000 对比 `--threads 1` 与 `32`：完整运行分别为 181.07 秒、180.72 秒，峰值分别为 123.40 GiB、251.08 GiB，预测逐项一致。32 线程仅快约 0.19%，未显示有效加速且内存约翻倍，正式脚本保持 1。`resnet_memory.conf` 已说明 Offline.target_qps 的含义，当前准确率模式下提高它不会加速。
