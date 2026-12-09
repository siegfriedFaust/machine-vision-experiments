# -*- coding: utf-8 -*-
"""
机器视觉课程实验二：基于霍夫变换的车道线检测
============================================================
流程：
  读取图像 -> 灰度化 -> 高斯平滑 -> Sobel 边缘 -> ROI 掩膜
  -> 霍夫变换（手写投票） -> 峰值检测 -> 左右车道线拟合 -> 叠加显示

说明：
  OpenCV 未安装，本程序全部用 numpy + Pillow 手写实现：
  卷积、Sobel、霍夫投票、直线拟合均为显式实现；
  Pillow 仅用于图像读写、画 ROI/直线、保存结果。

运行：
  python code/lane_detection.py [可选：图片路径]
  不传路径时自动读取 input/ 目录下的第一张图片。
============================================================
"""

import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from PIL import Image, ImageOps, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 路径与参数
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
INPUT_DIR = os.path.join(BASE_DIR, "input")
RESULT_DIR = os.path.join(BASE_DIR, "results")

MAX_SIDE = 960                 # 长边缩放上限，控制计算量
GAUSSIAN_SIZE = 5              # 高斯核尺寸
GAUSSIAN_SIGMA = 1.2           # 高斯核标准差
EDGE_PERCENTILE = 88           # ROI 内梯度幅值阈值分位数
EDGE_MIN_THRESHOLD = 40.0      # 梯度阈值下限

# ROI 梯形（按图像宽度/高度的比例给出）
ROI_TOP_Y = 0.56
ROI_BOTTOM_Y = 0.99
ROI_TOP_LEFT_X = 0.28
ROI_TOP_RIGHT_X = 0.72
ROI_BOTTOM_LEFT_X = 0.02
ROI_BOTTOM_RIGHT_X = 0.98

HOUGH_THETA_STEP = 1           # 角度分辨率（度）
HOUGH_RHO_RES = 1              # 距离分辨率（像素）
HOUGH_MIN_VOTES = 40           # 峰值最低票数
HOUGH_TOP_N = 40               # 最多取多少个峰值（虚线票数较低，需要多取一些）
SUPPRESS_THETA = 4             # 峰值抑制半径（角度方向）
SUPPRESS_RHO = 25              # 峰值抑制半径（rho 方向）

MIN_ABS_SLOPE = 0.30           # 车道线斜率 |dy/dx| 下限
MAX_ABS_SLOPE = 8.0            # 车道线斜率 |dy/dx| 上限
MAX_CANDIDATES_PER_SIDE = 30   # 每侧参与配对的候选线数量
REFINE_TOLERANCE = 6.0         # 用邻近边缘点精修直线的容差（像素）

# 黄色车道线颜色阈值（用于修正左线位置）
YELLOW_R_MIN = 150
YELLOW_G_MIN = 120
YELLOW_B_MAX = 190
YELLOW_RB_MIN = 45              # R-B 下限
YELLOW_GB_MIN = 20              # G-B 下限
YELLOW_MIN_PIXELS = 200         # 黄线像素数下限
YELLOW_SUPPORT_TOL = 10.0       # 判断候选线附近黄色像素的容差
YELLOW_REFINE_TOL = 15.0        # 用黄色像素精修直线的容差

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 基础图像处理（手写）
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
        "未找到输入图片。请把校园道路照片放到 %s（jpg/png），"
        "或运行：python code/lane_detection.py 图片路径" % INPUT_DIR)


def load_rgb(path, max_side=MAX_SIDE):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = float(max_side) / max(w, h)
        if scale < 1.0:
            im = im.resize((int(round(w * scale)), int(round(h * scale))),
                           Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8).copy()


def rgb_to_gray(rgb):
    r = rgb[:, :, 0].astype(np.float64)
    g = rgb[:, :, 1].astype(np.float64)
    b = rgb[:, :, 2].astype(np.float64)
    return 0.299 * r + 0.587 * g + 0.114 * b


def convolve2d(image, kernel):
    """手写二维卷积（零填充）。"""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    h, w = image.shape
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.zeros((h + 2 * ph, w + 2 * pw), dtype=np.float64)
    padded[ph:ph + h, pw:pw + w] = image
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            k = kernel[i, j]
            if k != 0.0:
                out += k * padded[i:i + h, j:j + w]
    return out


def gaussian_kernel(size=GAUSSIAN_SIZE, sigma=GAUSSIAN_SIGMA):
    """手写高斯核。"""
    kernel = np.zeros((size, size), dtype=np.float64)
    c = size // 2
    for i in range(size):
        for j in range(size):
            kernel[i, j] = np.exp(-((i - c) ** 2 + (j - c) ** 2) /
                                  (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel


def sobel_magnitude(gray):
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    return np.sqrt(gx * gx + gy * gy), gx, gy


def normalize_to_uint8(data):
    data = np.asarray(data, dtype=np.float64)
    lo, hi = float(data.min()), float(data.max())
    if hi - lo < 1e-12:
        return np.zeros(data.shape, dtype=np.uint8)
    return np.clip((data - lo) * (255.0 / (hi - lo)), 0, 255).round().astype(np.uint8)


# ---------------------------------------------------------------------------
# ROI
# ---------------------------------------------------------------------------
def build_roi_mask(h, w):
    """构造梯形 ROI 掩膜，返回 (mask, 顶点列表)。"""
    vertices = [
        (int(ROI_TOP_LEFT_X * w), int(ROI_TOP_Y * h)),
        (int(ROI_TOP_RIGHT_X * w), int(ROI_TOP_Y * h)),
        (int(ROI_BOTTOM_RIGHT_X * w), int(ROI_BOTTOM_Y * h)),
        (int(ROI_BOTTOM_LEFT_X * w), int(ROI_BOTTOM_Y * h)),
    ]
    mask_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask_img).polygon(vertices, fill=255)
    return np.asarray(mask_img) > 0, vertices


def yellow_mask(rgb, roi_mask):
    """按 RGB 颜色阈值提取黄色车道线像素（白线和灰色路面会被排除）。"""
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    mask = ((r > YELLOW_R_MIN) & (g > YELLOW_G_MIN) & (b < YELLOW_B_MAX) &
            ((r - b) > YELLOW_RB_MIN) & ((g - b) > YELLOW_GB_MIN) & roi_mask)
    return mask


# ---------------------------------------------------------------------------
# 霍夫变换（手写投票）
# ---------------------------------------------------------------------------
def hough_transform(edge_mask, theta_step=HOUGH_THETA_STEP, rho_res=HOUGH_RHO_RES):
    """
    直线霍夫变换：
        rho = x * cos(theta) + y * sin(theta)
    对每个边缘点、每个 theta 投票，返回累加器与坐标轴。
    """
    h, w = edge_mask.shape
    ys, xs = np.nonzero(edge_mask)
    diag = int(np.ceil(np.hypot(h, w)))
    theta_deg = np.arange(0, 180, theta_step, dtype=np.float64)
    theta_rad = np.deg2rad(theta_deg)
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)
    rho_vals = np.arange(-diag, diag + rho_res, rho_res, dtype=np.float64)
    n_rho = rho_vals.size

    acc = np.zeros((theta_deg.size, n_rho), dtype=np.int64)
    for ti in range(theta_deg.size):
        rho = xs * cos_t[ti] + ys * sin_t[ti]
        idx = np.rint(rho).astype(np.int64) + diag
        idx = np.clip(idx, 0, n_rho - 1)
        np.add.at(acc[ti], idx, 1)
    return acc, theta_deg, rho_vals, (xs, ys)


def find_hough_peaks(acc, theta_deg, rho_vals,
                     top_n=HOUGH_TOP_N, min_votes=HOUGH_MIN_VOTES):
    """局部最大值抑制法找峰值。"""
    work = acc.copy()
    peaks = []
    for _ in range(top_n):
        flat = int(np.argmax(work))
        ti, ri = np.unravel_index(flat, work.shape)
        votes = int(work[ti, ri])
        if votes < min_votes:
            break
        peaks.append({
            "theta_deg": float(theta_deg[ti]),
            "rho": float(rho_vals[ri]),
            "votes": votes,
            "ti": int(ti),
            "ri": int(ri),
        })
        t0 = max(0, ti - SUPPRESS_THETA)
        t1 = min(work.shape[0], ti + SUPPRESS_THETA + 1)
        r0 = max(0, ri - SUPPRESS_RHO)
        r1 = min(work.shape[1], ri + SUPPRESS_RHO + 1)
        work[t0:t1, r0:r1] = 0
    return peaks


# ---------------------------------------------------------------------------
# 由峰值得到直线 x = a*y + b，并精修
# ---------------------------------------------------------------------------
def peak_to_line(peak):
    """rho = x cos(theta) + y sin(theta)  =>  x = a*y + b。"""
    th = np.deg2rad(peak["theta_deg"])
    cos_t, sin_t = np.cos(th), np.sin(th)
    if abs(cos_t) < 1e-6:
        return None
    a = -sin_t / cos_t
    b = peak["rho"] / cos_t
    if not np.isfinite(a) or not np.isfinite(b):
        return None
    return a, b


def refine_line(a, b, xs, ys, tolerance=REFINE_TOLERANCE):
    """用落在候选直线附近的边缘点做最小二乘拟合 x = a*y + b。"""
    denom = np.sqrt(1.0 + a * a)
    dist = np.abs(xs - a * ys - b) / denom
    near = dist <= tolerance
    n = int(near.sum())
    if n < 50:
        return a, b, n

    yy = ys[near].astype(np.float64)
    xx = xs[near].astype(np.float64)
    syy = float(np.sum(yy * yy))
    sy = float(np.sum(yy))
    sxy = float(np.sum(xx * yy))
    sx = float(np.sum(xx))

    # 解 [syy sy; sy n] [a; b] = [sxy; sx]
    det = syy * n - sy * sy
    if abs(det) < 1e-9:
        return a, b, n
    a_new = (sxy * n - sx * sy) / det
    b_new = (syy * sx - sy * sxy) / det
    if not np.isfinite(a_new) or not np.isfinite(b_new):
        return a, b, n
    return float(a_new), float(b_new), n


def make_candidates(peaks, xs, ys, h, w):
    """把霍夫峰值转换成左右车道候选线，并按票数排序。"""
    left, right = [], []
    for p in peaks:
        line = peak_to_line(p)
        if line is None:
            continue
        a, b = line
        if abs(a) < 1e-6:
            continue
        slope = 1.0 / a  # dy/dx
        if abs(slope) < MIN_ABS_SLOPE or abs(slope) > MAX_ABS_SLOPE:
            continue

        a2, b2, near = refine_line(a, b, xs, ys)
        slope2 = 1.0 / a2 if abs(a2) > 1e-6 else 0.0
        if abs(slope2) < MIN_ABS_SLOPE or abs(slope2) > MAX_ABS_SLOPE:
            a2, b2, slope2 = a, b, slope

        # 以图像下半部分（底边）判断左右：左车道线 a<0，右车道线 a>0
        x_bottom = a2 * (h - 1) + b2
        cand = {
            "a": a2, "b": b2, "slope": slope2,
            "votes": p["votes"], "near": near,
            "theta_deg": p["theta_deg"], "rho": p["rho"],
            "x_bottom": x_bottom,
        }
        if a2 < 0:
            left.append(cand)
        else:
            right.append(cand)

    left.sort(key=lambda c: c["votes"], reverse=True)
    right.sort(key=lambda c: c["votes"], reverse=True)
    return left[:MAX_CANDIDATES_PER_SIDE], right[:MAX_CANDIDATES_PER_SIDE]


def line_x(cand, y):
    return cand["a"] * y + cand["b"]


def lane_intersection(lc, rc):
    """两条直线 x=a*y+b 的交点（消失点）。"""
    denom = lc["a"] - rc["a"]
    if abs(denom) < 1e-9:
        return None
    y = (rc["b"] - lc["b"]) / denom
    return line_x(lc, y), y


def pair_geometry_ok(lc, rc, h, w, y_chk):
    """检查一对左右车道线是否构成合理的当前车道。"""
    xl = line_x(lc, y_chk)
    xr = line_x(rc, y_chk)
    if not (0.0 <= xl < 0.5 * w < xr <= w - 1.0):
        return False
    lane_w = xr - xl
    if lane_w < 0.05 * w or lane_w > 1.0 * w:
        return False
    inter = lane_intersection(lc, rc)
    if inter is None:
        return False
    _, y_int = inter
    if not (y_int < 0.95 * h):
        return False
    return True


def line_params_from_ab(a, b):
    """由 x=a*y+b 还原 (theta, rho) 表示，用于输出和分析。"""
    s = np.sqrt(1.0 + a * a)
    sin_t = -a / s
    cos_t = 1.0 / s
    theta = float(np.degrees(np.arctan2(sin_t, cos_t)))
    if theta < 0:
        theta += 180.0
    return theta, float(b / s)


def count_near_line(cand, xs, ys, tolerance):
    """统计边缘/颜色点中距离候选直线不超过 tolerance 的像素数。"""
    if xs.size == 0:
        return 0
    dist = np.abs(xs - cand["a"] * ys - cand["b"]) / np.sqrt(1.0 + cand["a"] ** 2)
    return int(np.count_nonzero(dist <= tolerance))


def choose_lines(left, right, rgb, roi_mask, h, w):
    """
    选择当前（自车）车道的左右边界：
      1. 若 ROI 内检测到足够多的黄色像素，优先取“黄色支持度最高”的左线
         候选，并只用黄色像素做最小二乘精修（黄虚线票数低、峰值分散，
         这是比单纯按票数更稳定的做法）；
      2. 右线取中心窗口内票数最高、且与左线几何相容的白实线；
      3. 没有黄线时，在中心窗口内按票数选择左右组合。
    """
    y_chk = int(round(0.85 * h))
    max_votes = max([c["votes"] for c in left + right] + [0])
    min_votes = max(HOUGH_MIN_VOTES, int(0.12 * max_votes))

    left_ok = [c for c in left
               if 0.05 * w <= line_x(c, y_chk) <= 0.5 * w
               and c["votes"] >= min_votes]
    right_ok = [c for c in right
                if 0.5 * w <= line_x(c, y_chk) <= 0.95 * w
                and c["votes"] >= min_votes]

    # ---- 1. 黄色像素优先：找黄色支持度最高的左线候选并精修 ----
    yellow = yellow_mask(rgb, roi_mask)
    ys_y, xs_y = np.nonzero(yellow)
    if xs_y.size >= YELLOW_MIN_PIXELS:
        best_cand, best_support = None, 0
        for c in left:
            support = count_near_line(c, xs_y, ys_y, YELLOW_SUPPORT_TOL)
            if support > best_support:
                best_cand, best_support = c, support

        if best_cand is not None and best_support >= YELLOW_MIN_PIXELS:
            a2, b2, _ = refine_line(best_cand["a"], best_cand["b"],
                                    xs_y, ys_y, tolerance=YELLOW_REFINE_TOL)
            slope2 = 1.0 / a2 if abs(a2) > 1e-6 else 0.0
            if MIN_ABS_SLOPE <= abs(slope2) <= MAX_ABS_SLOPE:
                lc = dict(best_cand)
                lc["a"], lc["b"] = a2, b2
                lc["slope"] = slope2
                lc["x_bottom"] = a2 * (h - 1) + b2
                lc["theta_deg"], lc["rho"] = line_params_from_ab(a2, b2)
                lc["yellow_support"] = best_support
                lc["refined_by_yellow"] = True

                rights = [rc for rc in right_ok
                          if pair_geometry_ok(lc, rc, h, w, y_chk)]
                if rights:
                    rc = max(rights, key=lambda c: c["votes"])
                    return lc, rc
                if right_ok:
                    return lc, max(right_ok, key=lambda c: c["votes"])

    # ---- 2. 无黄线可用：中心窗口内按票数配对 ----
    candidates = []
    for lc in left_ok:
        for rc in right_ok:
            if pair_geometry_ok(lc, rc, h, w, y_chk):
                score = lc["votes"] + rc["votes"]
                candidates.append((score, lc, rc))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, lc, rc = candidates[0]
        return lc, rc

    # ---- 3. 后备：各自取票数最高的一条 ----
    l_best = left[0] if left else None
    r_best = right[0] if right else None
    return l_best, r_best


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def save_gray(path, arr):
    Image.fromarray(normalize_to_uint8(arr)).save(path)


def save_roi_overlay(rgb, mask, vertices, path):
    dimmed = (rgb.astype(np.float64) * 0.45).astype(np.uint8)
    out = dimmed.copy()
    out[mask] = rgb[mask]
    im = Image.fromarray(out)
    draw = ImageDraw.Draw(im)
    draw.line(vertices + [vertices[0]], fill=(255, 220, 0), width=3)
    im.save(path)


def plot_hough_accumulator(acc, theta_deg, rho_vals, peaks, path):
    fig, ax = plt.subplots(figsize=(11, 7))
    extent = [rho_vals[0], rho_vals[-1], theta_deg[0], theta_deg[-1]]
    im = ax.imshow(np.log1p(acc), aspect="auto", origin="lower",
                   extent=extent, cmap="hot")
    ax.set_xlabel("rho（像素）")
    ax.set_ylabel("theta（度）")
    ax.set_title("霍夫变换累加器（log(1+votes)）")
    for p in peaks:
        ax.plot(p["rho"], p["theta_deg"], "o", markersize=9,
                markerfacecolor="none", markeredgecolor="cyan", linewidth=1.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def drawing_top_y(left, right, h):
    """
    绘制上边界：默认为 ROI 顶部；
    若左右线在 ROI 内已经相交（消失点），则止于交点，避免在消失点上方画出 X 形交叉。
    """
    y_top = int(ROI_TOP_Y * h)
    if left is not None and right is not None:
        inter = lane_intersection(left, right)
        if inter is not None:
            y_top = int(round(max(float(y_top), inter[1])))
    return min(max(y_top, 0), h - 2)


def draw_lane_result(rgb, left, right, h, w, path):
    """在原图上画车道线；若左右线都存在，用半透明绿色填充车道区域。"""
    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    y_bottom = h - 1
    y_top = drawing_top_y(left, right, h)

    def clipped_points(c):
        pts = []
        for y in range(y_bottom, y_top - 1, -2):
            x = line_x(c, y)
            pts.append((min(max(x, 0.0), w - 1.0), y))
        return pts

    def visible_points(c):
        # 只画真正落在画面内的部分，避免沿着图像边界画出一条假线
        pts = []
        for y in range(y_bottom, y_top - 1, -2):
            x = line_x(c, y)
            if 0.0 <= x <= w - 1.0:
                pts.append((x, y))
        return pts

    if left is not None and right is not None:
        polygon = clipped_points(left) + list(reversed(clipped_points(right)))
        draw.polygon(polygon, fill=(0, 255, 120, 70))

    width = max(4, int(round(w / 160)))
    for cand, color in ((left, (255, 60, 60, 255)),
                        (right, (60, 140, 255, 255))):
        if cand is None:
            continue
        pts = visible_points(cand)
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=width)

    out = Image.alpha_composite(base, overlay).convert("RGB")
    out.save(path)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    input_path = find_input_image(sys.argv[1] if len(sys.argv) > 1 else None)

    t0 = time.perf_counter()
    print("[1/6] 读取图像：%s" % input_path)
    rgb = load_rgb(input_path)
    h, w = rgb.shape[:2]
    gray = rgb_to_gray(rgb)
    Image.fromarray(rgb).save(os.path.join(RESULT_DIR, "00_input.png"))
    save_gray(os.path.join(RESULT_DIR, "01_gray.png"), gray)

    print("[2/6] 高斯平滑 + Sobel 边缘检测...")
    blur = convolve2d(gray, gaussian_kernel())
    save_gray(os.path.join(RESULT_DIR, "02_gaussian.png"), blur)
    mag, gx, gy = sobel_magnitude(blur)

    print("[3/6] 构造 ROI 并提取边缘点...")
    mask, vertices = build_roi_mask(h, w)
    roi_values = mag[mask]
    threshold = max(EDGE_MIN_THRESHOLD, float(np.percentile(roi_values, EDGE_PERCENTILE)))
    edges = (mag >= threshold) & mask
    save_roi_overlay(rgb, mask, vertices, os.path.join(RESULT_DIR, "03_roi.png"))
    save_gray(os.path.join(RESULT_DIR, "04_edges.png"), edges.astype(np.float64) * 255.0)
    print("      ROI 边缘点数量：%d" % int(edges.sum()))

    print("[4/6] 霍夫变换投票...")
    acc, theta_deg, rho_vals, (xs, ys) = hough_transform(edges)
    peaks = find_hough_peaks(acc, theta_deg, rho_vals)
    print("      检出峰值数量：%d" % len(peaks))

    print("[5/6] 左右车道线拟合...")
    left_cands, right_cands = make_candidates(peaks, xs, ys, h, w)
    left, right = choose_lines(left_cands, right_cands, rgb, mask, h, w)

    plot_hough_accumulator(acc, theta_deg, rho_vals, peaks,
                           os.path.join(RESULT_DIR, "05_hough_accumulator.png"))
    draw_lane_result(rgb, left, right, h, w,
                     os.path.join(RESULT_DIR, "06_lane_result.png"))

    # 可视化选定直线（只画画面内可见的部分）
    overlay = rgb.copy()
    im = Image.fromarray(overlay)
    dr = ImageDraw.Draw(im)
    y_top = drawing_top_y(left, right, h)
    for cand, color in ((left, (255, 60, 60)), (right, (60, 140, 255))):
        if cand is None:
            continue
        pts = []
        for y in range(h - 1, y_top - 1, -2):
            x = line_x(cand, y)
            if 0.0 <= x <= w - 1.0:
                pts.append((x, y))
        if len(pts) >= 2:
            dr.line(pts, fill=color, width=max(3, w // 220))
    im.save(os.path.join(RESULT_DIR, "07_lane_lines_only.png"))

    elapsed = time.perf_counter() - t0

    # ---- 文本汇总 ----
    lines = []
    lines.append("实验二：基于霍夫变换的车道线检测 —— 结果汇总")
    lines.append("=" * 62)
    lines.append("输入图像      : %s" % input_path)
    lines.append("处理尺寸      : %d x %d (W x H)" % (w, h))
    lines.append("总耗时        : %.2f 秒" % elapsed)
    lines.append("")
    lines.append("参数：")
    lines.append("  高斯核        : %d x %d, sigma=%.2f" % (GAUSSIAN_SIZE, GAUSSIAN_SIZE, GAUSSIAN_SIGMA))
    lines.append("  边缘阈值      : max(%.1f, ROI 梯度 %.0f%% 分位) = %.2f"
                 % (EDGE_MIN_THRESHOLD, EDGE_PERCENTILE, threshold))
    lines.append("  ROI 顶点      : %s" % vertices)
    lines.append("  Hough 分辨率  : theta %.1f°, rho %.1f px"
                 % (HOUGH_THETA_STEP, HOUGH_RHO_RES))
    lines.append("  峰值最低票数  : %d" % HOUGH_MIN_VOTES)
    lines.append("  黄色像素数量  : %d" % int(yellow_mask(rgb, mask).sum()))
    lines.append("")
    lines.append("霍夫峰值（按票数排序）：")
    lines.append("  %-4s %-10s %-10s %-8s" % ("#", "theta(deg)", "rho(px)", "votes"))
    for i, p in enumerate(peaks, 1):
        lines.append("  %-4d %-10.1f %-10.1f %-8d"
                     % (i, p["theta_deg"], p["rho"], p["votes"]))
    lines.append("")
    if left is None and right is None:
        lines.append("检测结果：未找到有效车道线。")
    else:
        if left is not None:
            source = "（黄色像素精修）" if left.get("refined_by_yellow") else ""
            lines.append("左车道线：theta=%.1f°, rho=%.1f, 票数=%d, "
                         "斜率 dy/dx=%.3f, 底边 x=%.1f%s"
                         % (left["theta_deg"], left["rho"], left["votes"],
                            left["slope"], left["x_bottom"], source))
            if left.get("refined_by_yellow"):
                lines.append("  左线黄色像素支持：%d" % left["yellow_support"])
        else:
            lines.append("左车道线：未检出")
        if right is not None:
            lines.append("右车道线：theta=%.1f°, rho=%.1f, 票数=%d, "
                         "斜率 dy/dx=%.3f, 底边 x=%.1f"
                         % (right["theta_deg"], right["rho"], right["votes"],
                            right["slope"], right["x_bottom"]))
        else:
            lines.append("右车道线：未检出")
        if left is not None and right is not None:
            y_chk = int(round(0.85 * h))
            xl = line_x(left, y_chk)
            xr = line_x(right, y_chk)
            lines.append("85%% 高度处车道宽度：%.1f 像素" % (xr - xl))
            xl_b = line_x(left, h - 1)
            xr_b = line_x(right, h - 1)
            lines.append("底边外推车道宽度：%.1f 像素（左线可能已移出画面）"
                         % (xr_b - xl_b))
            inter = lane_intersection(left, right)
            if inter is not None:
                lines.append("两线交点（消失点）：x=%.1f, y=%.1f" % inter)
            lines.append("绘制上边界：y=%d" % drawing_top_y(left, right, h))
    lines.append("")
    lines.append("输出文件：")
    for name, desc in [
        ("00_input.png", "算法输入图像"),
        ("01_gray.png", "灰度图"),
        ("02_gaussian.png", "高斯平滑结果"),
        ("03_roi.png", "ROI 掩膜（黄色梯形）"),
        ("04_edges.png", "ROI 内边缘点"),
        ("05_hough_accumulator.png", "霍夫累加器（青色圈为峰值）"),
        ("06_lane_result.png", "最终车道线检测结果"),
        ("07_lane_lines_only.png", "仅车道线叠加"),
    ]:
        lines.append("  %-26s %s" % (name, desc))

    text = "\n".join(lines)
    with open(os.path.join(RESULT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    print("\n完成，结果已保存到：%s" % RESULT_DIR)


if __name__ == "__main__":
    main()
