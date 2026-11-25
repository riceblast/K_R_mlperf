#!/usr/bin/env python3
"""重复现有 val_map，生成更大的样本列表，不复制图片。"""

from pathlib import Path

# 修改目标总条数，必须为 50000 的正整数倍；不接受命令行参数。
TARGET_COUNT = 500000
SOURCE_FILE = Path("/mnt/sdb2/yxr/K_R_benchmarks/resnet_data/dataset/val_map.txt")
OUTPUT_FILE = Path(
    f"/mnt/sdb2/yxr/K_R_benchmarks/inference/resnet_output/val_map_{TARGET_COUNT}.txt"
)


def main():
    if TARGET_COUNT <= 0 or TARGET_COUNT % 50000 != 0:
        raise SystemExit("错误：TARGET_COUNT 必须为 50000 的正整数倍。")

    lines = [line.strip() for line in SOURCE_FILE.read_text().splitlines() if line.strip()]
    if len(lines) != 50000:
        raise SystemExit(f"错误：源列表应有 50000 条有效记录，实际为 {len(lines)} 条。")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(("\n".join(lines) + "\n") * (TARGET_COUNT // 50000))
    print(f"已生成 {OUTPUT_FILE}，共 {TARGET_COUNT} 条记录。")


if __name__ == "__main__":
    main()
