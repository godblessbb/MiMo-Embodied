#!/usr/bin/env python3
# Copyright 2025 Xiaomi Corporation.
"""
模型下载脚本
下载 MiMo-Embodied-7B 模型到指定目录
"""

import os
import argparse
from huggingface_hub import snapshot_download


def download_model(model_dir="./models/MiMo-Embodied-7B"):
    """
    从 HuggingFace 下载 MiMo-Embodied-7B 模型

    参数:
        model_dir: 模型保存的目录路径
    """
    print(f"开始下载模型到: {model_dir}")
    print("=" * 60)

    # 创建目录
    os.makedirs(model_dir, exist_ok=True)

    try:
        # 下载模型
        snapshot_download(
            repo_id="XiaomiMiMo/MiMo-Embodied-7B",
            local_dir=model_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
        )

        print("=" * 60)
        print(f"✓ 模型下载完成！")
        print(f"✓ 模型位置: {os.path.abspath(model_dir)}")
        print()
        print("使用方法:")
        print(f'  python inference.py --model_path "{os.path.abspath(model_dir)}"')
        print()
        print("或者修改 inference.py 中的 model_path 变量为:")
        print(f'  model_path = "{os.path.abspath(model_dir)}"')

    except Exception as e:
        print(f"✗ 下载失败: {e}")
        print()
        print("如果遇到网络问题，可以尝试:")
        print("1. 设置 HuggingFace 镜像:")
        print("   export HF_ENDPOINT=https://hf-mirror.com")
        print("2. 或使用代理")
        return False

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 MiMo-Embodied 模型")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="./models/MiMo-Embodied-7B",
        help="模型保存目录 (默认: ./models/MiMo-Embodied-7B)",
    )

    args = parser.parse_args()
    download_model(args.model_dir)
