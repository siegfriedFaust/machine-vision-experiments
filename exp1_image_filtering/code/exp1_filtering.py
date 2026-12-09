# -*- coding: utf-8 -*-
"""
机器视觉课程实验一：图像滤波与特征提取
============================================================
任务：
  1. 用 Sobel 算子对自拍图像做滤波（X/Y 方向 + 梯度幅值）
  2. 用给定卷积核 8 * [[1,0,-1],[2,0,-2],[1,0,-1]] 做滤波
  3. 可视化图像的颜色直方图（R/G/B 三通道）
  4. 提取纹理特征并保存为 .npy（灰度共生矩阵 GLCM，附 LBP 直方图）

约束：
  滤波、颜色直方图、纹理特征全部手写实现；
  未调用 OpenCV / skimage / scipy 等库中的滤波、直方图、纹理 API。
  PIL 只用于读写/缩放图像，numpy 只用于基础数组运算，
  matplotlib 只用于把计算结果画成图。

运行：
  python code/exp1_filtering.py [可选：图片路径]
  不传路径时自动读取 input/ 目录下的第一张图片。
  结果统一输出到 results/ 目录。
============================================================
"""

import os
import sys
import time

# 让控制台在 Windows 下也能正确显示中文
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image, ImageOps
import matplotlib

matplotlib.use("Agg")  # 无界面环境下保存图片
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 路径与全局配置
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
INPUT_DIR = os.path.join(BASE_DIR, "input")
RESULT_DIR = os.path.join(BASE_DIR, "results")

MAX_SIDE = 1200        # 长边超过该值时缩放，仅为了控制手写算法的计算量
GLCM_LEVELS = 32       # GLCM 灰度量化级数
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

# Sobel 算子
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)

# 题目给定的卷积核：(1 0 -1; 2 0 -2; 1 0 -1)
GIVEN_KERNEL = np.array([[1, 0, -1],
                         [2, 0, -2],
                         [1, 0, -1]], dtype=np.float64)

# 纹理特征名称与 GLCM 方向
FEATURE_NAMES = ["Contrast", "Correlation", "Energy", "Homogeneity", "Entropy"]
GLCM_DIRECTIONS = [("0°", 0, 1), ("45°", -1, 1), ("90°", -1, 0), ("135°", -1, -1)]

# matplotlib 中文字体（找不到时会自动回退，不影响结果）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 1. 图像读取与基础处理
# ---------------------------------------------------------------------------
def find_input_image(cli_path=None):
    """确定输入图片路径：优先命令行参数，否则取 input/ 下第一张图。"""
    if cli_path:
        if not os.path.isfile(cli_path):
            raise FileNotFoundError("指定的图片不存在：%s" % cli_path)
        return os.path.abspath(cli_path)

    if os.path.isdir(INPUT_DIR):
        candidates = sorted(
            f for f in os.listdir(INPUT_DIR) if f.lower().endswith(IMAGE_EXTS)
        )
        if candidates:
            return os.path.join(INPUT_DIR, candidates[0])

    raise FileNotFoundError(
        "未找到输入图片。请把自拍照片放到 %s 目录（jpg/png），"
        "或运行：python code/exp1_filtering.py 图片路径" % INPUT_DIR
    )


def load_rgb(path, max_side=MAX_SIDE):
    """读取图片为 RGB 的 numpy 数组，必要时按长边缩放（PIL 仅做 IO 预处理）。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = float(max_side) / max(w, h)
        if scale < 1.0:
            im = im.resize((int(round(w * scale)), int(round(h * scale))),
                           Image.LANCZOS)
        arr = np.asarray(im, dtype=np.uint8).copy()
    return arr


def rgb_to_gray(rgb):
    """手写灰度化：Y = 0.299R + 0.587G + 0.114B（未调用 cvtColor）。"""
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    return 0.299 * r + 0.587 * g + 0.114 * b


# ---------------------------------------------------------------------------
# 2. 手写二维卷积（滤波核心）
# ---------------------------------------------------------------------------
def convolve2d(image, kernel):
    """
    手写二维卷积（零填充）：
        out[y, x] = sum_{i,j} kernel[i, j] * padded[y + i, x + j]
    只使用数组切片与逐元素乘法，不调用任何滤波函数。
    """
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    h, w = image.shape
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    # 手动零填充
    padded = np.zeros((h + 2 * ph, w + 2 * pw), dtype=np.float64)
    padded[ph:ph + h, pw:pw + w] = image

    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            k = kernel[i, j]
            if k == 0.0:
                continue
            out += k * padded[i:i + h, j:j + w]
    return out


def normalize_to_uint8(data):
    """手写线性归一化到 0~255，用于显示/保存滤波结果。"""
    data = np.asarray(data, dtype=np.float64)
    lo = float(data.min())
    hi = float(data.max())
    if hi - lo < 1e-12:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (data - lo) * (255.0 / (hi - lo))
    return np.clip(scaled.round(), 0, 255).astype(np.uint8)


def save_gray(path, array_uint8):
    """把单通道结果保存为 PNG。"""
    Image.fromarray(array_uint8).save(path)


# ---------------------------------------------------------------------------
# 3. 手写颜色直方图
# ---------------------------------------------------------------------------
def color_histogram(rgb, bins=256):
    """
    手写颜色直方图：逐像素计数，不调用 np.histogram / cv2.calcHist 等。
    返回 shape=(3, bins)，依次为 R/G/B 通道的像素计数。
    """
    hists = np.zeros((3, bins), dtype=np.int64)
    for c in range(3):
        channel = rgb[:, :, c].reshape(-1).tolist()
        hist = hists[c]
        for v in channel:
            hist[v] += 1
    return hists


def plot_color_histogram(hists, save_path):
    """可视化 R/G/B 直方图（2x2：三通道叠加 + 分通道）。"""
    colors = [("R", "#d62728"), ("G", "#2ca02c"), ("B", "#1f77b4")]
    x = np.arange(hists.shape[1])

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.reshape(-1)

    # 左上：三通道叠加
    ax = axes[0]
    for c, (name, color) in enumerate(colors):
        ax.plot(x, hists[c], color=color, linewidth=1.0, label=name)
    ax.set_title("RGB 三通道直方图（叠加）")
    ax.set_xlabel("灰度级")
    ax.set_ylabel("像素数")
    ax.set_xlim(0, 255)
    ax.legend(loc="upper right")

    # 其余三幅：分通道填充
    for c, (name, color) in enumerate(colors):
        ax = axes[c + 1]
        ax.fill_between(x, hists[c], color=color, alpha=0.55, linewidth=0)
        ax.set_title("%s 通道直方图" % name)
        ax.set_xlabel("灰度级")
        ax.set_ylabel("像素数")
        ax.set_xlim(0, 255)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. 手写纹理特征（GLCM + LBP）
# ---------------------------------------------------------------------------
def quantize_gray(gray, levels=GLCM_LEVELS):
    """把 0~255 灰度线性量化到 0~levels-1。"""
    q = (gray.astype(np.float64) / 256.0 * levels).astype(np.int64)
    return np.clip(q, 0, levels - 1)


def glcm_matrix(quant, levels, dy, dx):
    """
    手写灰度共生矩阵：
        对每一对相邻像素 (i, j) 计数，得到 levels x levels 的矩阵。
    计数使用普通 Python 循环，不调用库中的纹理函数。
    """
    h, w = quant.shape

    # 根据偏移方向确定参与统计的像素范围
    if dy >= 0:
        y0, y1 = 0, h - dy
    else:
        y0, y1 = -dy, h
    if dx >= 0:
        x0, x1 = 0, w - dx
    else:
        x0, x1 = -dx, w

    a = quant[y0:y1, x0:x1].reshape(-1).tolist()
    b = quant[y0 + dy:y1 + dy, x0 + dx:x1 + dx].reshape(-1).tolist()

    counts = [[0] * levels for _ in range(levels)]
    for va, vb in zip(a, b):
        counts[va][vb] += 1

    m = np.asarray(counts, dtype=np.float64)
    m = m + m.T  # 对称化
    total = m.sum()
    if total > 0:
        m /= total
    return m


def glcm_features(p):
    """
    手写 GLCM 五个常用特征：
      Contrast    对比度
      Correlation 相关性
      Energy      能量
      Homogeneity 同质性
      Entropy     熵
    """
    levels = p.shape[0]
    i = np.arange(levels, dtype=np.float64).reshape(levels, 1)
    j = np.arange(levels, dtype=np.float64).reshape(1, levels)
    diff = i - j

    contrast = float(np.sum(p * (diff ** 2)))
    energy = float(np.sum(p ** 2))
    homogeneity = float(np.sum(p / (1.0 + np.abs(diff))))

    mu_i = float(np.sum(i * p))
    mu_j = float(np.sum(j * p))
    sigma_i = float(np.sqrt(np.sum(p * (i - mu_i) ** 2)))
    sigma_j = float(np.sqrt(np.sum(p * (j - mu_j) ** 2)))
    if sigma_i < 1e-12 or sigma_j < 1e-12:
        correlation = 0.0
    else:
        correlation = float(
            np.sum(p * (i - mu_i) * (j - mu_j)) / (sigma_i * sigma_j)
        )

    positive = p[p > 0]
    entropy = float(-np.sum(positive * np.log2(positive)))

    return np.array([contrast, correlation, energy, homogeneity, entropy],
                    dtype=np.float64)


def lbp_image(gray):
    """
    手写局部二值模式 LBP：
    以 3x3 邻域中心像素为阈值，得到 8 位二进制编码。
    """
    gray = np.asarray(gray, dtype=np.float64)
    h, w = gray.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.float64)
    padded[1:-1, 1:-1] = gray

    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                 (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros((h, w), dtype=np.uint16)
    for bit, (dy, dx) in enumerate(neighbors):
        nb = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        code |= (nb >= gray).astype(np.uint16) << bit
    return code


def lbp_histogram(code, bins=256):
    """手写 LBP 直方图（归一化），逐像素计数。"""
    hist = np.zeros(bins, dtype=np.int64)
    values = code.reshape(-1).tolist()
    for v in values:
        hist[v] += 1
    return hist.astype(np.float64) / float(code.size)


def plot_glcm(glcms, save_path):
    """把 4 个方向的 GLCM 画成热图（仅可视化）。"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.reshape(-1)
    for ax, (label, _dy, _dx), m in zip(axes, GLCM_DIRECTIONS, glcms):
        im = ax.imshow(m, cmap="viridis")
        ax.set_title("GLCM 方向 %s" % label)
        ax.set_xlabel("灰度级 j")
        ax.set_ylabel("灰度级 i")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_lbp_histogram(hist, save_path):
    """LBP 直方图可视化。"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(hist.size), hist, width=1.0, color="#4c72b0")
    ax.set_title("LBP 纹理特征直方图（归一化）")
    ax.set_xlabel("LBP 编码（0~255）")
    ax.set_ylabel("频率")
    ax.set_xlim(0, 255)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. 结果对比图
# ---------------------------------------------------------------------------
def plot_comparison(rgb, sobel_mag, given_out, save_path):
    """原图 / Sobel 梯度幅值 / 给定卷积核结果 三图对比。"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(rgb)
    axes[0].set_title("原始图像")
    axes[0].axis("off")

    axes[1].imshow(sobel_mag, cmap="gray")
    axes[1].set_title("Sobel 梯度幅值")
    axes[1].axis("off")

    axes[2].imshow(given_out, cmap="gray")
    axes[2].set_title("给定卷积核滤波结果")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    input_path = find_input_image(sys.argv[1] if len(sys.argv) > 1 else None)

    t_start = time.perf_counter()
    print("[1/6] 读取图像：%s" % input_path)
    rgb = load_rgb(input_path)
    gray = rgb_to_gray(rgb)
    h, w = gray.shape
    print("      处理尺寸：%d x %d" % (w, h))

    # 保存算法输入图，便于报告直接引用
    Image.fromarray(rgb).save(os.path.join(RESULT_DIR, "00_input.png"))

    # ---- Sobel 滤波 ----
    print("[2/6] Sobel 滤波（手写卷积）...")
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    sobel_mag = np.sqrt(gx ** 2 + gy ** 2)

    save_gray(os.path.join(RESULT_DIR, "01_sobel_gx.png"), normalize_to_uint8(gx))
    save_gray(os.path.join(RESULT_DIR, "02_sobel_gy.png"), normalize_to_uint8(gy))
    save_gray(os.path.join(RESULT_DIR, "03_sobel_magnitude.png"),
              normalize_to_uint8(sobel_mag))

    # ---- 给定卷积核滤波 ----
    print("[3/6] 给定卷积核滤波（手写卷积）...")
    given_out = convolve2d(gray, GIVEN_KERNEL)
    save_gray(os.path.join(RESULT_DIR, "04_given_kernel.png"),
              normalize_to_uint8(given_out))

    # ---- 颜色直方图 ----
    print("[4/6] 颜色直方图（手写计数）...")
    hists = color_histogram(rgb, bins=256)
    plot_color_histogram(hists, os.path.join(RESULT_DIR, "05_color_histogram.png"))
    np.save(os.path.join(RESULT_DIR, "color_histogram.npy"), hists)

    # ---- GLCM 纹理特征 ----
    print("[5/6] GLCM 纹理特征（手写共生矩阵）...")
    quant = quantize_gray(gray, GLCM_LEVELS)
    glcms = []
    feature_rows = []
    for label, dy, dx in GLCM_DIRECTIONS:
        m = glcm_matrix(quant, GLCM_LEVELS, dy, dx)
        glcms.append(m)
        feature_rows.append(glcm_features(m))
        print("      方向 %s 完成" % label)
    texture_features = np.vstack(feature_rows)  # shape (4, 5)
    np.save(os.path.join(RESULT_DIR, "texture_features.npy"), texture_features)
    plot_glcm(glcms, os.path.join(RESULT_DIR, "06_glcm.png"))

    # ---- LBP（补充纹理特征）----
    print("[6/6] LBP 纹理特征（手写编码）...")
    lbp = lbp_image(gray)
    lbp_hist = lbp_histogram(lbp, bins=256)
    np.save(os.path.join(RESULT_DIR, "lbp_histogram.npy"), lbp_hist)
    save_gray(os.path.join(RESULT_DIR, "07_lbp.png"),
              lbp.astype(np.uint8))
    plot_lbp_histogram(lbp_hist, os.path.join(RESULT_DIR, "08_lbp_histogram.png"))

    # ---- 汇总对比图 ----
    plot_comparison(rgb, sobel_mag, given_out,
                    os.path.join(RESULT_DIR, "09_comparison.png"))

    elapsed = time.perf_counter() - t_start

    # ---- 文本结果汇总 ----
    mean_features = texture_features.mean(axis=0)
    glcm_table = ["方向    " + "  ".join("%12s" % n for n in FEATURE_NAMES)]
    for (label, _dy, _dx), row in zip(GLCM_DIRECTIONS, texture_features):
        glcm_table.append("%-6s  " % label +
                          "  ".join("%12.6f" % v for v in row))
    glcm_table.append("%-6s  " % "均值" +
                      "  ".join("%12.6f" % v for v in mean_features))

    summary = []
    summary.append("实验一：图像滤波与特征提取 —— 结果汇总")
    summary.append("=" * 60)
    summary.append("输入图像      : %s" % input_path)
    summary.append("处理尺寸      : %d x %d (W x H)" % (w, h))
    summary.append("总耗时        : %.2f 秒" % elapsed)
    summary.append("")
    summary.append("Sobel X 核    : %s" % SOBEL_X.tolist())
    summary.append("Sobel Y 核    : %s" % SOBEL_Y.tolist())
    summary.append("给定卷积核    : %s" % [[1, 0, -1], [2, 0, -2], [1, 0, -1]])
    summary.append("")
    summary.append("Sobel 梯度幅值: min=%.3f, max=%.3f, mean=%.3f"
                   % (sobel_mag.min(), sobel_mag.max(), sobel_mag.mean()))
    summary.append("给定核响应    : min=%.3f, max=%.3f, mean=%.3f"
                   % (given_out.min(), given_out.max(), given_out.mean()))
    summary.append("")
    summary.append("颜色直方图（每通道峰值位置 / 峰值像素数）：")
    for c, name in enumerate("RGB"):
        peak_bin = int(np.argmax(hists[c]))
        summary.append("  %s: bin=%d, count=%d" % (name, peak_bin, int(hists[c, peak_bin])))
    summary.append("")
    summary.append("GLCM 纹理特征（量化 %d 级，行=方向，列=特征）：" % GLCM_LEVELS)
    summary.append("特征定义：Contrast/Correlation/Energy/Homogeneity/Entropy")
    summary.extend(glcm_table)
    summary.append("")
    summary.append("LBP 直方图: 已保存 lbp_histogram.npy（256 维，归一化频率）")
    summary.append("")
    summary.append("输出文件：")
    summary.append("  00_input.png             算法输入图像")
    summary.append("  01_sobel_gx.png          Sobel X 方向响应")
    summary.append("  02_sobel_gy.png          Sobel Y 方向响应")
    summary.append("  03_sobel_magnitude.png   Sobel 梯度幅值")
    summary.append("  04_given_kernel.png      给定卷积核滤波结果")
    summary.append("  05_color_histogram.png   颜色直方图")
    summary.append("  06_glcm.png              GLCM 可视化")
    summary.append("  07_lbp.png               LBP 编码图")
    summary.append("  08_lbp_histogram.png     LBP 直方图")
    summary.append("  09_comparison.png        结果对比图")
    summary.append("  texture_features.npy     GLCM 纹理特征 (4 x 5)")
    summary.append("  color_histogram.npy      颜色直方图 (3 x 256)")
    summary.append("  lbp_histogram.npy        LBP 直方图 (256,)")

    summary_text = "\n".join(summary)
    with open(os.path.join(RESULT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")
    print("\n" + summary_text)
    print("\n完成，结果已保存到：%s" % RESULT_DIR)


if __name__ == "__main__":
    main()
