# 机器视觉课程实验

本仓库包含机器视觉课程四次实验的源代码、原始输入图像、算法分析文档与实验报告。

## 实验一览

| 实验 | 内容 | 主要方法 | 代码 |
|---|---|---|---|
| 实验一 | 图像滤波与特征提取 | 手写 Sobel 滤波、给定卷积核滤波、颜色直方图、GLCM + LBP 纹理特征 | `exp1_image_filtering/code/exp1_filtering.py` |
| 实验二 | 车道线检测 | 灰度化 → 高斯平滑 → Sobel 边缘 → ROI 掩膜 → 手写霍夫投票 → 峰值检测 → 左右车道线拟合 | `exp2_lane_detection/code/lane_detection.py` |
| 实验三 | 学号识别 | 灰度化 → 自适应二值化 → 连通域分割 → 倾斜校正 → MNIST 28×28 归一化 → 预训练模型推理 | `exp3_student_id/code/recognize_student_id.py` |
| 实验四 | 校园共享单车检测 | YOLOv8m（COCO 预训练）推理 → 保留 bicycle / motorcycle → 类别无关 NMS 去重 | `exp4_shared_bike/code/detect_shared_bikes.py` |

各实验的详细算法分析见对应目录下的 `实验X_算法分析.md`，完整报告见根目录的 `机器视觉课程实验报告.docx` / `.pdf`。

## 目录结构

```
machine-vision-experiments/
├── exp1_image_filtering/
│   ├── code/exp1_filtering.py
│   ├── input/                      # 原始拍摄图像
│   ├── results/                    # 运行后生成（不纳入版本控制）
│   ├── requirements.txt
│   └── 实验一_算法分析.md
├── exp2_lane_detection/
│   ├── code/lane_detection.py
│   ├── input/                      # 原始道路图像
│   ├── test/make_test_road.py      # 合成测试图（可选）
│   ├── requirements.txt
│   └── 实验二_算法分析.md
├── exp3_student_id/
│   ├── code/recognize_student_id.py
│   ├── code/evaluate_pretrained.py # 评测预训练模型准确率
│   ├── input/student_id.jpg
│   ├── data/                       # MNIST 数据集，首次运行自动下载（不纳入版本控制）
│   ├── requirements.txt
│   └── 实验三_算法分析.md
├── exp4_shared_bike/
│   ├── code/detect_shared_bikes.py
│   ├── code/run_full_scenes.py     # 原始整景照片批量检测（补充对比）
│   ├── input/                      # 原始照片与裁剪近景 bike_crop.jpg
│   ├── models/                     # YOLOv8m 权重，首次运行自动下载（不纳入版本控制）
│   ├── requirements.txt
│   └── 实验四_算法分析.md
├── .gitignore
└── README.md
```

## 环境要求

- 操作系统：Windows 11（代码本身跨平台）
- Python：3.9
- 每个实验的依赖见各自的 `requirements.txt`

```bash
# 示例
cd exp1_image_filtering
pip install -r requirements.txt
```

> PyTorch 建议按本机 CUDA / CPU 环境从官网选择对应安装命令；若只做 CPU 推理，安装 CPU 版本即可。

## 运行方式

每个实验均支持“不传参数时自动读取 `input/` 目录下的第一张图片”：

```bash
# 实验一
cd exp1_image_filtering
python code/exp1_filtering.py            # 或 python code/exp1_filtering.py 图片路径

# 实验二
cd exp2_lane_detection
python code/lane_detection.py

# 实验三（首次运行会从 hf-mirror 下载约 763 KB 预训练模型）
cd exp3_student_id
python code/recognize_student_id.py
python code/evaluate_pretrained.py       # 可选：在 MNIST 测试集上评测准确率，会自动下载数据集

# 实验四（首次运行会下载约 52 MB 的 yolov8m.pt）
cd exp4_shared_bike
python code/detect_shared_bikes.py       # 默认使用 input/bike_crop.jpg
python code/run_full_scenes.py           # 可选：批量检测原始整景照片
```

所有结果统一输出到各实验的 `results/` 目录。

## 实现约束说明

- **实验一、实验二**：滤波、直方图、纹理特征、Sobel、霍夫投票与直线拟合均为手写实现，未调用 OpenCV / skimage / scipy 等库中的对应 API；Pillow 仅用于图像读写与绘制，NumPy 仅用于数组运算。
- **实验三、实验四**：只加载预训练模型做推理，不进行任何训练。实验三使用 HuggingFace 上的 `fxmarty/resnet-tiny-mnist`；实验四使用 Ultralytics YOLOv8m COCO 预训练权重。
- 实验四原始整景照片中共享单车遮挡严重，正式输入采用从原照片裁出的近景 `input/bike_crop.jpg`；整景检测结果作为补充对比放在 `results/full_scene/`。

## 版本管理说明

本仓库只跟踪源代码、原始输入图像、依赖文件、算法分析文档和实验报告。以下内容可由运行重新生成，已通过 `.gitignore` 排除：

- `results/` 下所有输出图像与统计文件
- 模型权重（`*.pt` / `*.pth`）、数据集缓存（`exp3_student_id/data/`）
- `*.npy`、临时文件、`__pycache__` 等中间产物
- 报告生成工具与预览图（`report_build/`、`report_preview/`）
