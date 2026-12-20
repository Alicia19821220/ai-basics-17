# B16 经典CNN图像分类架构对比

## 题目任务
实现并对比 LeNet、AlexNetMini、VGGNetMini 三种 CNN。

## 实现要点
按 MNIST 输入的 LeNet / AlexNetMini / VGGNetMini 结构；统一 15 epoch 训练与评估。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 97.45 分；LeNet 96.45% / AlexNetMini 98.1% / VGGNetMini 97.8%，平均 97.45%。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 导出 3 模型 bundle；权重未提交。
