# -*- coding: utf-8 -*-
"""
机器视觉课程实验三：学号识别（加载预训练模型，不训练）
============================================================
流程：
  学号照片 -> 灰度化 -> 自适应二值化 -> 连通域分割
  -> 自动估计文字倾斜角并去倾斜 -> 重新分割
  -> 每个数字归一化为 MNIST 28x28 -> 预训练模型推理 -> 拼接学号

模型：
  HuggingFace 上的预训练 MNIST 分类模型 fxmarty/resnet-tiny-mnist
  （约 18.4 万参数的 tiny ResNet，MNIST 测试集准确率约 98.4%）。
  本程序只加载权重做推理，不进行任何训练。
  如果本机没有缓存，会通过 https://hf-mirror.com 下载（约 763 KB）。

运行：
  python code/recognize_student_id.py [可选：图片路径]
  不传路径时自动读取 input/ 目录下的第一张图片。
============================================================
"""

import os

# 必须在导入 transformers / huggingface_hub 之前设置
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import math
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoConfig, ResNetForImageClassification

# ---------------------------------------------------------------------------
# 路径与参数
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
INPUT_DIR = os.path.join(BASE_DIR, "input")
RESULT_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = os.path.join(BASE_DIR, "data")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

MODEL_NAME = "fxmarty/resnet-tiny-mnist"
MODEL_URL = "https://huggingface.co/fxmarty/resnet-tiny-mnist"

BLUR_RADIUS = 25          # 自适应阈值用的局部均值窗口半径
INK_OFFSET = 20           # 灰度比局部均值暗多少判为墨迹
MIN_AREA_RATIO = 0.00015  # 连通域最小面积（相对整图）
MIN_HEIGHT_RATIO = 0.04   # 连通域最小高度（相对图像高度）
TOP_MARGIN_RATIO = 0.05   # 忽略图像最上方区域（纸边/阴影）
RIGHT_MARGIN_RATIO = 0.90 # 忽略图像最右侧区域（纸边）

EXPECTED_DIGITS = 10      # 学号位数
DILATION = 1              # 笔画加粗 1 像素，使笔画粗细更接近 MNIST
DIGIT_BOX = 20            # MNIST 规范：数字先缩放到 20x20，再放入 28x28
NORM_MEAN, NORM_STD = 0.45, 0.22  # 该预训练模型的归一化参数（已验证）

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def find_input_image(cli_path=None):
    if cli_path:
        if not os.path.isfile(cli_path):
            raise FileNotFoundError("指定的图片不存在：%s" % cli_path)
        return os.path.abspath(cli_path)
    if os.path.isdir(INPUT_DIR):
        files = sorted(f for f in os.listdir(INPUT_DIR)
                       if f.lower().endswith(IMAGE_EXTS))
        if files:
            return os.path.join(INPUT_DIR, files[0])
    raise FileNotFoundError(
        "未找到输入图片。请把学号照片放到 %s（jpg/png），"
        "或运行：python code/recognize_student_id.py 图片路径" % INPUT_DIR)


def get_font(size):
    for path in ("C:/Windows/Fonts/msyh.ttc",
                 "C:/Windows/Fonts/simhei.ttf",
                 "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_model():
    """加载预训练模型（只推理，不训练）。"""
    config = AutoConfig.from_pretrained(MODEL_NAME)
    model = ResNetForImageClassification.from_pretrained(MODEL_NAME,
                                                         config=config)
    model.eval()
    return model, config


# ---------------------------------------------------------------------------
# 二值化与连通域分割
# ---------------------------------------------------------------------------
def adaptive_ink_mask(gray_img):
    """手写自适应阈值：灰度明显低于局部均值的像素判为墨迹。"""
    gray = np.asarray(gray_img, dtype=np.float64)
    local_mean = np.asarray(gray_img.filter(ImageFilter.BoxBlur(BLUR_RADIUS)),
                            dtype=np.float64)
    return gray < (local_mean - INK_OFFSET)


def connected_digits(mask, min_area, min_height, top_margin, right_margin):
    """8 邻域连通域标记 + 尺寸过滤，返回按 x 排序的数字候选。"""
    labeled, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    objects = ndimage.find_objects(labeled)
    candidates = []
    for label_id, sl in enumerate(objects, 1):
        if sl is None:
            continue
        ys, xs = sl
        h = ys.stop - ys.start
        w = xs.stop - xs.start
        if h < min_height or w < 10:
            continue
        if ys.start < top_margin or xs.stop > right_margin:
            continue
        area = int(np.count_nonzero(labeled[sl] == label_id))
        if area < min_area:
            continue
        candidates.append({
            "label_id": label_id,
            "x0": xs.start, "y0": ys.start,
            "x1": xs.stop, "y1": ys.stop,
            "w": w, "h": h, "area": area,
        })
    candidates.sort(key=lambda c: c["x0"])
    return labeled, candidates


def estimate_text_angle(labeled, candidates):
    """用各数字质心的连线估计文字基线倾角（度）。"""
    if len(candidates) < 2:
        return 0.0
    centers = []
    for c in candidates:
        ys, xs = np.nonzero(labeled == c["label_id"])
        centers.append((float(xs.mean()), float(ys.mean())))
    centers = np.asarray(centers, dtype=np.float64)
    slope, _ = np.polyfit(centers[:, 0], centers[:, 1], 1)
    angle = math.degrees(math.atan(slope))
    # 倾角通常很小，限制在 ±20° 内，避免异常值把图像转坏
    return float(np.clip(angle, -20.0, 20.0))


# ---------------------------------------------------------------------------
# MNIST 规范化
# ---------------------------------------------------------------------------
def prepare_digit(digit_mask, dilation=DILATION, box=DIGIT_BOX):
    """
    把分割出的数字变成 MNIST 风格 28x28：
      1. 笔画加粗，使粗细接近 MNIST；
      2. 按外接框裁切；
      3. 长边缩放到 20 像素，保持宽高比；
      4. 放入 28x28 画布并按质心居中。
    返回 float32 数组，取值 0~1。
    """
    m = digit_mask.astype(np.uint8)
    if dilation > 0:
        m = ndimage.binary_dilation(m, structure=np.ones((dilation, dilation))
                                    ).astype(np.uint8)
    ys, xs = np.nonzero(m)
    crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255
    h, w = crop.shape
    scale = float(box) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.LANCZOS),
                         dtype=np.float64) / 255.0

    canvas = np.zeros((28, 28), dtype=np.float64)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized

    # 按质心平移到图像中心，与 MNIST 的预处理保持一致
    total = canvas.sum()
    if total > 0:
        yy, xx = np.mgrid[0:28, 0:28]
        cy = (canvas * yy).sum() / total
        cx = (canvas * xx).sum() / total
        sy = int(round(14 - cy))
        sx = int(round(14 - cx))
        shifted = np.zeros_like(canvas)
        ys0, ys1 = max(0, -sy), min(28, 28 - sy)
        xs0, xs1 = max(0, -sx), min(28, 28 - sx)
        shifted[ys0 + sy:ys1 + sy, xs0 + sx:xs1 + sx] = \
            canvas[ys0:ys1, xs0:xs1]
        canvas = shifted
    return canvas.astype(np.float32)


def classify(model, digit_images):
    """批量推理，返回每个数字的预测类别和置信度。"""
    batch = torch.from_numpy(np.stack(digit_images))[:, None, :, :]
    batch = (batch - NORM_MEAN) / NORM_STD
    with torch.no_grad():
        logits = model(batch).logits
        probs = torch.softmax(logits, dim=1)
    confidences, preds = probs.max(dim=1)
    return preds.cpu().numpy().tolist(), confidences.cpu().numpy().tolist(), \
        probs.cpu().numpy()


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def save_mask(path, mask):
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def draw_components(rgb, candidates, path):
    im = rgb.copy()
    draw = ImageDraw.Draw(im)
    font = get_font(max(24, im.width // 60))
    for idx, c in enumerate(candidates):
        draw.rectangle([c["x0"], c["y0"], c["x1"], c["y1"]],
                       outline=(255, 0, 0), width=max(3, im.width // 500))
        draw.text((c["x0"], max(0, c["y0"] - int(1.2 * font.size))),
                  str(idx), fill=(255, 0, 0), font=font)
    im.save(path)


def draw_result(rgb, candidates, digits, confidences, recognized, path):
    im = rgb.copy()
    draw = ImageDraw.Draw(im)
    font = get_font(max(28, im.width // 45))
    small = get_font(max(22, im.width // 70))

    # 顶部结果条
    banner_h = int(font.size * 2.2)
    draw.rectangle([0, 0, im.width, banner_h], fill=(0, 0, 0))
    draw.text((20, int(font.size * 0.35)),
              "识别结果：%s" % recognized, fill=(0, 255, 120), font=font)

    for c, d, conf in zip(candidates, digits, confidences):
        draw.rectangle([c["x0"], c["y0"], c["x1"], c["y1"]],
                       outline=(255, 60, 60), width=max(3, im.width // 500))
        label = "%d  %.2f" % (d, conf)
        tx = c["x0"]
        ty = max(banner_h + 2, c["y0"] - int(1.3 * small.size))
        bbox = draw.textbbox((tx, ty), label, font=small)
        draw.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2],
                       fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=(0, 255, 120), font=small)
    im.save(path)


def plot_digit_grid(digit_images, digits, confidences, path):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
    axes = axes.reshape(-1)
    for i, ax in enumerate(axes):
        if i >= len(digit_images):
            ax.axis("off")
            continue
        ax.imshow(digit_images[i], cmap="gray", vmin=0, vmax=1)
        ax.set_title("预测 %d（%.3f）" % (digits[i], confidences[i]),
                     fontsize=11)
        ax.axis("off")
    fig.suptitle("送入预训练模型的 28×28 数字", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    input_path = find_input_image(sys.argv[1] if len(sys.argv) > 1 else None)

    t0 = time.perf_counter()
    print("[1/6] 读取图像：%s" % input_path)
    rgb_pil = Image.open(input_path).convert("RGB")
    gray_pil = rgb_pil.convert("L")
    rgb_pil.save(os.path.join(RESULT_DIR, "00_input.png"))
    gray_pil.save(os.path.join(RESULT_DIR, "01_gray.png"))

    print("[2/6] 自适应二值化 + 连通域分割...")
    h, w = gray_pil.height, gray_pil.width
    mask = adaptive_ink_mask(gray_pil)
    save_mask(os.path.join(RESULT_DIR, "02_binary.png"), mask)

    min_area = max(200, int(MIN_AREA_RATIO * h * w))
    labeled, candidates = connected_digits(
        mask, min_area=min_area,
        min_height=int(MIN_HEIGHT_RATIO * h),
        top_margin=int(TOP_MARGIN_RATIO * h),
        right_margin=int(RIGHT_MARGIN_RATIO * w))
    print("      初次分割候选数字：%d 个" % len(candidates))

    print("[3/6] 估计文字倾角并去倾斜...")
    angle = estimate_text_angle(labeled, candidates)
    print("      估计倾角：%.2f°（PIL 旋转角度）" % angle)
    if abs(angle) > 0.5:
        paper = int(np.median(np.asarray(gray_pil)))
        fill = (paper, paper, paper)
        gray_pil = gray_pil.rotate(angle, resample=Image.BICUBIC,
                                   expand=False, fillcolor=paper)
        rgb_pil = rgb_pil.rotate(angle, resample=Image.BICUBIC,
                                 expand=False, fillcolor=fill)
        rgb_pil.save(os.path.join(RESULT_DIR, "01b_deskewed.png"))
        mask = adaptive_ink_mask(gray_pil)
        save_mask(os.path.join(RESULT_DIR, "02b_binary_deskewed.png"), mask)
        labeled, candidates = connected_digits(
            mask, min_area=min_area,
            min_height=int(MIN_HEIGHT_RATIO * h),
            top_margin=int(TOP_MARGIN_RATIO * h),
            right_margin=int(RIGHT_MARGIN_RATIO * w))
        print("      去倾斜后候选数字：%d 个" % len(candidates))

    # 如果检测到多余的大连通域，只保留面积最大的 EXPECTED_DIGITS 个
    if len(candidates) > EXPECTED_DIGITS:
        keep = sorted(candidates, key=lambda c: c["area"],
                      reverse=True)[:EXPECTED_DIGITS]
        candidates = sorted(keep, key=lambda c: c["x0"])
    if len(candidates) != EXPECTED_DIGITS:
        print("      警告：期望 %d 个数字，实际检测到 %d 个，结果可能不完整。"
              % (EXPECTED_DIGITS, len(candidates)))

    draw_components(rgb_pil, candidates,
                    os.path.join(RESULT_DIR, "03_components.png"))

    print("[4/6] 归一化为 MNIST 28x28...")
    digit_images = []
    for c in candidates:
        digit_mask = (labeled == c["label_id"])
        digit_images.append(prepare_digit(digit_mask))
    np.save(os.path.join(RESULT_DIR, "digits_28x28.npy"),
            np.stack(digit_images))

    print("[5/6] 加载预训练模型并推理（不训练）...")
    model, config = load_model()
    n_params = sum(p.numel() for p in model.parameters())
    digits, confidences, probs = classify(model, digit_images)
    recognized = "".join(str(d) for d in digits)
    print("      识别结果：%s" % recognized)
    print("      各位置信度：%s" % [round(c, 3) for c in confidences])

    print("[6/6] 保存结果与可视化...")
    plot_digit_grid(digit_images, digits, confidences,
                    os.path.join(RESULT_DIR, "04_digits_28x28.png"))
    draw_result(rgb_pil, candidates, digits, confidences, recognized,
                os.path.join(RESULT_DIR, "05_result.png"))
    with open(os.path.join(RESULT_DIR, "recognized_id.txt"), "w",
              encoding="utf-8") as f:
        f.write(recognized + "\n")

    elapsed = time.perf_counter() - t0

    # ---- 文本汇总 ----
    lines = []
    lines.append("实验三：学号识别 —— 结果汇总")
    lines.append("=" * 62)
    lines.append("输入图像      : %s" % input_path)
    lines.append("图像尺寸      : %d x %d (W x H)" % (w, h))
    lines.append("估计倾角      : %.2f°" % angle)
    lines.append("检测数字个数  : %d" % len(candidates))
    lines.append("识别结果      : %s" % recognized)
    lines.append("总耗时        : %.2f 秒" % elapsed)
    lines.append("")
    lines.append("预训练模型    : %s" % MODEL_NAME)
    lines.append("模型来源      : %s" % MODEL_URL)
    lines.append("模型参数量    : %d" % n_params)
    lines.append("归一化参数    : mean=%.2f, std=%.2f" % (NORM_MEAN, NORM_STD))
    lines.append("是否训练      : 否（只加载预训练权重做推理）")
    lines.append("")
    lines.append("每个数字：")
    lines.append("  %-4s %-24s %-8s %-10s" % ("#", "bbox(x0,y0,x1,y1)",
                                                "预测", "置信度"))
    for i, (c, d, conf) in enumerate(zip(candidates, digits, confidences)):
        lines.append("  %-4d (%4d,%4d)-(%4d,%4d)   %-8d %.4f"
                     % (i, c["x0"], c["y0"], c["x1"], c["y1"], d, conf))
    lines.append("")
    lines.append("输出文件：")
    for name, desc in [
        ("00_input.png", "算法输入图像"),
        ("01_gray.png", "灰度图"),
        ("02_binary.png", "自适应二值化结果"),
        ("01b_deskewed.png", "去倾斜后的图像（若发生旋转）"),
        ("02b_binary_deskewed.png", "去倾斜后的二值图"),
        ("03_components.png", "数字分割候选框"),
        ("04_digits_28x28.png", "归一化后的 28x28 数字及预测"),
        ("05_result.png", "最终识别结果标注"),
        ("digits_28x28.npy", "10 个 28x28 输入数组"),
        ("recognized_id.txt", "识别出的学号"),
    ]:
        lines.append("  %-26s %s" % (name, desc))

    text = "\n".join(lines)
    with open(os.path.join(RESULT_DIR, "summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    print("\n完成，结果已保存到：%s" % RESULT_DIR)


if __name__ == "__main__":
    main()
