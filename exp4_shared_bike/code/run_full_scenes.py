# -*- coding: utf-8 -*-
"""对 input/ 中的原始整景照片批量运行检测，结果放在 results/full_scene/。"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from detect_shared_bikes import (BASE_DIR, INPUT_DIR, RESULT_DIR,
                                 IMAGE_EXTS, load_model, process_image)


def main():
    model = load_model()
    out_root = os.path.join(RESULT_DIR, "full_scene")
    os.makedirs(out_root, exist_ok=True)

    files = sorted(f for f in os.listdir(INPUT_DIR)
                   if f.lower().endswith(IMAGE_EXTS)
                   and os.path.splitext(f)[0] != "bike_crop")
    payloads = []
    lines = []
    lines.append("实验四：原始整景照片批量检测（补充对比）")
    lines.append("=" * 62)
    lines.append("模型：YOLOv8m（COCO 预训练，仅推理，不训练）")
    lines.append("说明：整排/整堆共享单车遮挡严重，检测框可能覆盖多辆车。")
    lines.append("")

    for name in files:
        path = os.path.join(INPUT_DIR, name)
        out_dir = os.path.join(out_root, os.path.splitext(name)[0])
        print("\n===== 处理：%s =====" % name)
        payload = process_image(model, path, out_dir)
        payloads.append(payload)
        lines.append("%s" % name)
        lines.append("  尺寸：%d x %d，检出：%d 个"
                     % (payload["image_size"]["width"],
                        payload["image_size"]["height"],
                        payload["count"]))
        for d in payload["detections"]:
            lines.append("    %-8.4f %-14s %s"
                         % (d["score"], d["class_cn"], d["box_xyxy"]))
        lines.append("")

    with open(os.path.join(out_root, "summary_all.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
