# B04 预训练目标检测模型推理

## 题目任务
使用 COCO 预训练 Faster R-CNN 做单张图像推理，按置信度阈值过滤检测结果。

## 实现要点
torch.inference_mode 前向；score_value + 1e-6 < threshold 跳过；返回 boxes/labels/scores；阈值分析 0.3/0.5/0.7。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 100 分；run_inference 与 filter_predictions 一致率均为 1。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 无需学生权重；本地首次运行下载 COCO 预训练权重（约 175MB）。
