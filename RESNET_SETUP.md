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
