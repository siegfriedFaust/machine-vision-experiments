# -*- coding: utf-8 -*-
"""生成一张合成透视道路图，仅用于验证霍夫变换流程（不用于最终提交）。"""

import os
import numpy as np
from PIL import Image, ImageDraw

W, H = 1280, 720
HORIZON = 300
CENTER = W // 2
rng = np.random.default_rng(0)

# 天空渐变
img = np.zeros((H, W, 3), dtype=np.float64)
for y in range(HORIZON):
    t = y / HORIZON
    img[y, :] = [135 + 70 * t, 190 + 40 * t, 235 + 10 * t]
# 草地
img[HORIZON:, :] = [45, 95, 45]
# 轻微噪声
noise = rng.integers(-10, 11, size=(H, W, 1))
img = np.clip(img + noise, 0, 255).astype(np.uint8)

im = Image.fromarray(img)
draw = ImageDraw.Draw(im)


def road_edges(y):
    """给定图像行 y，返回道路左右边缘的 x 坐标（透视：越远越窄）。"""
    ratio = (y - HORIZON) / (H - HORIZON)
    half = 18 + (620 - 18) * ratio
    return CENTER - half, CENTER + half


# 道路面
poly = [(road_edges(HORIZON)[0], HORIZON),
        (road_edges(H - 1)[0], H - 1),
        (road_edges(H - 1)[1], H - 1),
        (road_edges(HORIZON)[1], HORIZON)]
draw.polygon(poly, fill=(68, 68, 72))

# 左右实线
for side in range(2):
    prev = None
    for y in range(HORIZON, H, 2):
        x = road_edges(y)[side]
        if prev is not None:
            t = (y - HORIZON) / (H - HORIZON)
            width = int(2 + 9 * t)
            draw.line([prev, (x, y)], fill=(245, 245, 240), width=width)
        prev = (x, y)

# 中间虚线
for y in range(HORIZON + 4, H, 2):
    if ((y - HORIZON) // 38) % 2 == 0:
        t = (y - HORIZON) / (H - HORIZON)
        width = int(2 + 8 * t)
        draw.line([(CENTER, y), (CENTER, y + 2)], fill=(250, 250, 245), width=width)

# 两侧加一些深色树丛作为干扰边缘
for _ in range(30):
    x = int(rng.integers(0, W))
    y = int(rng.integers(HORIZON - 50, HORIZON + 90))
    r = int(rng.integers(15, 45))
    draw.ellipse([x - r, y - r, x + r, y + r], fill=(30, 70, 35))

out_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, "synthetic_road.png")
im.save(out_path)
print("saved:", out_path)
