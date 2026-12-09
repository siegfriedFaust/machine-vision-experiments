# -*- coding: utf-8 -*-
"""
机器视觉课程实验四：校园共享单车检测（加载预训练模型，不训练）
============================================================
流程：
  读取图像 -> 预训练 COCO 检测模型 YOLOv8m 推理
  -> 只保留 bicycle / motorcycle 两类
  -> 类别无关 NMS 去重 -> 输出检测框、置信度、标注图

模型：
  Ultralytics YOLOv8m，COCO 预训练权重（yolov8m.pt，约 52 MB）。
  COCO 的 bicycle 对应共享单车，motorcycle 可覆盖部分共享电动车。
  本程序只加载预训练权重做推理，不进行任何训练。

输入说明：
  原始拍摄的整排/整堆共享单车遮挡非常严重，COCO 检测器容易把
  多辆车合并成一个框。因此实验采用从原照片中裁出的近景局部
  （input/bike_crop.jpg，约 4 辆车）作为正式输入；
  原图整景检测结果放在 results/full_scene/ 作为补充对比。

运行：
  python code/detect_shared_bikes.py [可选：图片路径]
  不传路径时优先读取 input/bike_crop.jpg，否则读取 input/ 第一张图。
============================================================
"""

import json
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import nms
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 路径与参数
# ---------------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CODE_DIR)
INPUT_DIR = os.path.join(BASE_DIR, "input")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "yolov8m.pt")
MODEL_URL = "https://hf-mirror.com/techzizou/yolov8m/resolve/main/yolov8m.pt"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
# Ultralytics 的 COCO 类别索引：1=bicycle，3=motorcycle
TARGET_IDS = {1, 3}
RAW_CLASS_CN = {1: "自行车", 3: "摩托车/电动车"}

IMGSZ = 1280          # 推理输入尺寸，越大越利于中小目标
CONF_THRESHOLD = 0.20  # 密集场景下适当降低阈值
NMS_IOU = 0.45         # 类别无关 NMS（bicycle/motorcycle 视为同一目标）
MAX_BOX_AREA_RATIO = 0.75  # 去掉覆盖整幅图的大框


def find_input_image(cli_path=None):
    if cli_path:
        if not os.path.isfile(cli_path):
            raise FileNotFoundError("指定的图片不存在：%s" % cli_path)
        return os.path.abspath(cli_path)

    crop_path = os.path.join(INPUT_DIR, "bike_crop.jpg")
    if os.path.isfile(crop_path):
        return crop_path

    if os.path.isdir(INPUT_DIR):
        files = sorted(f for f in os.listdir(INPUT_DIR)
                       if f.lower().endswith(IMAGE_EXTS))
        if files:
            return os.path.join(INPUT_DIR, files[0])
    raise FileNotFoundError(
        "未找到输入图片。请把共享单车照片放到 %s（jpg/png），"
        "或运行：python code/detect_shared_bikes.py 图片路径" % INPUT_DIR)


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


def ensure_model():
    if os.path.isfile(MODEL_PATH):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("本地没有 %s，正在从镜像下载..." % MODEL_PATH)
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("下载完成：%s" % MODEL_PATH)


def load_model():
    ensure_model()
    model = YOLO(MODEL_PATH)
    return model


# ---------------------------------------------------------------------------
# 推理与后处理
# ---------------------------------------------------------------------------
def run_detection(model, image):
    """YOLOv8 推理 + 过滤 + 类别无关 NMS，返回共享单车检测列表。"""
    W, H = image.size
    result = model.predict(source=np.array(image), imgsz=IMGSZ,
                           conf=CONF_THRESHOLD, classes=sorted(TARGET_IDS),
                           verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    keep_pre = []
    for i, (box, score, cls) in enumerate(zip(boxes, scores, classes)):
        x1, y1, x2, y2 = [float(v) for v in box]
        w, h = x2 - x1, y2 - y1
        if w < 10 or h < 10:
            continue
        if w * h > MAX_BOX_AREA_RATIO * W * H:
            continue
        if w / max(h, 1e-6) > 6.0 or h / max(w, 1e-6) > 6.0:
            continue
        keep_pre.append(i)

    if not keep_pre:
        return []

    boxes = boxes[keep_pre]
    scores = scores[keep_pre]
    classes = classes[keep_pre]
    # 类别无关 NMS：同一辆车的 bicycle/motorcycle 重复框只保留得分高的
    keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores),
               NMS_IOU).tolist()

    dets = []
    for i in keep:
        box = boxes[i]
        raw_name = result.names.get(int(classes[i]), str(int(classes[i])))
        x1, y1, x2, y2 = [float(v) for v in box]
        dets.append({
            "class": raw_name,
            "class_cn": RAW_CLASS_CN.get(int(classes[i]), raw_name),
            "score": round(float(scores[i]), 4),
            "box_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "center": [round((x1 + x2) / 2.0, 1), round((y1 + y2) / 2.0, 1)],
        })
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def draw_box(draw, box, color, text, font, width=5):
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    bbox = draw.textbbox((x1 + 3, max(0, y1 - font.size - 6)), text, font=font)
    draw.rectangle([bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2],
                   fill=color)
    draw.text((x1 + 3, max(0, y1 - font.size - 6)), text,
              fill=(255, 255, 255), font=font)


def draw_result(image, dets, path):
    im = image.copy()
    draw = ImageDraw.Draw(im)
    font = get_font(max(22, im.width // 40))
    width = max(4, im.width // 250)

    banner_h = int(font.size * 2.1)
    draw.rectangle([0, 0, im.width, banner_h], fill=(0, 0, 0))
    title = "检测到 %d 辆共享单车" % len(dets)
    draw.text((18, int(font.size * 0.3)), title,
              fill=(0, 255, 120), font=font)

    for d in dets:
        color = (0, 255, 80) if d["class"] == "bicycle" else (255, 170, 0)
        text = "共享单车 %.2f" % d["score"]
        draw_box(draw, d["box_xyxy"], color, text, font, width)
    im.save(path)


def make_crops(image, dets, path):
    if not dets:
        canvas = Image.new("RGB", (720, 110), (30, 30, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 35), "未检测到共享单车",
                  fill=(255, 80, 80), font=get_font(30))
        canvas.save(path)
        return

    font = get_font(22)
    crops = []
    for d in dets:
        x1, y1, x2, y2 = d["box_xyxy"]
        mx = 0.10 * (x2 - x1)
        my = 0.10 * (y2 - y1)
        box = (max(0, int(x1 - mx)), max(0, int(y1 - my)),
               min(image.width, int(x2 + mx)), min(image.height, int(y2 + my)))
        crop = image.crop(box)
        if crop.width < 2 or crop.height < 2:
            continue
        new_h = 150
        new_w = max(40, int(crop.width * new_h / crop.height))
        crops.append((crop.resize((new_w, new_h), Image.LANCZOS), d))

    gap = 10
    label_h = 34
    total_w = sum(c.width for c, _ in crops) + gap * (len(crops) + 1)
    canvas = Image.new("RGB", (max(220, total_w), 150 + label_h + gap * 2),
                       (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    x = gap
    for crop, d in crops:
        canvas.paste(crop, (x, gap))
        draw.text((x, gap + 150 + 4), "共享单车 %.2f" % d["score"],
                  fill=(0, 255, 120), font=font)
        x += crop.width + gap
    canvas.save(path)


# ---------------------------------------------------------------------------
# 单张图片处理
# ---------------------------------------------------------------------------
def process_image(model, image_path, out_dir, note=""):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    image.save(os.path.join(out_dir, "00_input.png"))

    t_infer = time.perf_counter()
    dets = run_detection(model, image)
    infer_time = time.perf_counter() - t_infer

    draw_result(image, dets, os.path.join(out_dir, "01_result.png"))
    make_crops(image, dets, os.path.join(out_dir, "02_bicycle_crops.png"))

    n_params = sum(p.numel() for p in model.model.parameters())
    elapsed = time.perf_counter() - t0

    payload = {
        "input": os.path.abspath(image_path),
        "image_size": {"width": image.width, "height": image.height},
        "model": "YOLOv8m (COCO pretrained)",
        "model_file": MODEL_PATH,
        "model_url": MODEL_URL,
        "model_params": n_params,
        "training": "无（加载 COCO 预训练权重，仅推理）",
        "imgsz": IMGSZ,
        "score_threshold": CONF_THRESHOLD,
        "nms_iou": NMS_IOU,
        "count": len(dets),
        "note": note,
        "detections": dets,
    }
    with open(os.path.join(out_dir, "detections.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("实验四：校园共享单车检测 —— 结果汇总")
    lines.append("=" * 62)
    lines.append("输入图像      : %s" % os.path.abspath(image_path))
    lines.append("图像尺寸      : %d x %d (W x H)" % (image.width, image.height))
    lines.append("预训练模型    : YOLOv8m（COCO 预训练）")
    lines.append("模型来源      : %s" % MODEL_URL)
    lines.append("模型参数量    : %d" % n_params)
    lines.append("是否训练      : 否（只加载预训练权重做推理）")
    lines.append("推理尺寸      : %d" % IMGSZ)
    lines.append("置信度阈值    : %.2f" % CONF_THRESHOLD)
    lines.append("NMS IoU       : %.2f（类别无关）" % NMS_IOU)
    lines.append("推理耗时      : %.2f 秒" % infer_time)
    lines.append("总耗时        : %.2f 秒" % elapsed)
    if note:
        lines.append("说明          : %s" % note)
    lines.append("")
    lines.append("检测结果：共 %d 辆共享单车" % len(dets))
    if dets:
        lines.append("  %-4s %-14s %-8s %-30s %-20s"
                     % ("#", "模型原始类别", "置信度", "框 (x1,y1,x2,y2)",
                        "中心 (cx,cy)"))
        for i, d in enumerate(dets):
            lines.append("  %-4d %-14s %-8.4f %-30s %-20s"
                         % (i, d["class_cn"], d["score"],
                            str(d["box_xyxy"]), str(d["center"])))
    else:
        lines.append("  未检测到共享单车。")
    lines.append("")
    lines.append("输出文件：")
    for name, desc in [
        ("00_input.png", "算法输入图像"),
        ("01_result.png", "检测结果标注图"),
        ("02_bicycle_crops.png", "检测目标裁剪展示"),
        ("detections.json", "检测框坐标、置信度和参数"),
    ]:
        lines.append("  %-26s %s" % (name, desc))

    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    print(text)
    return payload


def main():
    input_path = find_input_image(sys.argv[1] if len(sys.argv) > 1 else None)
    note = ""
    crop_info = os.path.join(INPUT_DIR, "crop_info.txt")
    if os.path.isfile(crop_info) and os.path.abspath(input_path).startswith(
            os.path.abspath(INPUT_DIR)):
        with open(crop_info, "r", encoding="utf-8") as f:
            note = f.read().strip().replace("\n", "；")

    print("[1/3] 加载预训练模型（只推理，不训练）...")
    model = load_model()
    print("[2/3] 推理与后处理...")
    print("[3/3] 保存结果...")
    process_image(model, input_path, RESULT_DIR, note=note)
    print("\n完成，结果已保存到：%s" % RESULT_DIR)


if __name__ == "__main__":
    main()
