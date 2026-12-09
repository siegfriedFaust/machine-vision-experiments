# -*- coding: utf-8 -*-
"""
评测实验三使用的预训练 MNIST 模型（只测试，不训练）。
输出：results/model_accuracy.txt
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import sys
import time
import numpy as np
import torch
import torchvision

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from transformers import AutoConfig, ResNetForImageClassification

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_NAME = "fxmarty/resnet-tiny-mnist"
NORM_MEAN, NORM_STD = 0.45, 0.22


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    n_eval = 2000

    print("[1/3] 加载预训练模型（只推理）...")
    config = AutoConfig.from_pretrained(MODEL_NAME)
    model = ResNetForImageClassification.from_pretrained(MODEL_NAME,
                                                         config=config)
    model.eval()

    print("[2/3] 加载 MNIST 测试集...")
    test = torchvision.datasets.MNIST(root=DATA_DIR, train=False,
                                      download=True)
    n_eval = min(n_eval, len(test))
    xs = np.stack([np.asarray(test[i][0], dtype=np.float32)
                   for i in range(n_eval)]) / 255.0
    x = torch.from_numpy(xs).unsqueeze(1)
    x = (x - NORM_MEAN) / NORM_STD
    y = torch.tensor([test[i][1] for i in range(n_eval)])

    print("[3/3] 推理 %d 张测试图..." % n_eval)
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model(x).logits.argmax(dim=1)
    elapsed = time.perf_counter() - t0

    correct = (preds == y)
    accuracy = correct.float().mean().item()
    per_class = []
    for d in range(10):
        idx = (y == d)
        per_class.append((d, int(idx.sum()),
                          correct[idx].float().mean().item()))

    n_params = sum(p.numel() for p in model.parameters())
    lines = []
    lines.append("实验三：预训练 MNIST 模型评测（仅测试，不训练）")
    lines.append("=" * 56)
    lines.append("模型        : %s" % MODEL_NAME)
    lines.append("参数量      : %d" % n_params)
    lines.append("测试样本数  : %d（MNIST 测试集）" % n_eval)
    lines.append("归一化      : mean=%.2f, std=%.2f" % (NORM_MEAN, NORM_STD))
    lines.append("总体准确率  : %.4f（%.2f%%）" % (accuracy, accuracy * 100))
    lines.append("推理耗时    : %.2f 秒（CPU）" % elapsed)
    lines.append("")
    lines.append("分类别准确率：")
    for d, count, acc in per_class:
        lines.append("  数字 %d: %4d 张, 准确率 %.4f" % (d, count, acc))

    text = "\n".join(lines)
    with open(os.path.join(RESULT_DIR, "model_accuracy.txt"), "w",
              encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
