#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载 B17 需要的 bert-base-uncased 预训练权重到 pretrained/bert-base-uncased/。

默认走 hf-mirror 镜像（HuggingFace 直连常超时）；如需改镜像可设置环境变量 HF_ENDPOINT。
下载文件约 420MB：config.json、tokenizer 文件、model.safetensors。
"""
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    raise SystemExit("请先安装依赖：pip install huggingface_hub")

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "pretrained" / "bert-base-uncased"
TARGET.mkdir(parents=True, exist_ok=True)

FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "model.safetensors",
]

for fn in FILES:
    print(f"downloading {fn} ...", flush=True)
    hf_hub_download(repo_id="bert-base-uncased", filename=fn, local_dir=str(TARGET))

print("完成，文件在:", TARGET)
