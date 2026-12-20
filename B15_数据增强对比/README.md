# B15 数据增强对比

## 题目任务
对比 MNIST 上未增强与数据增强两种训练策略。

## 实现要点
RandomAffine(±10°, ±0.1, 0.90~1.10) + ToTensor + Normalize；baseline/augmented 使用相同网络与训练参数；全量 60k 重训。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 99.05 分；baseline_accuracy=99.5%，augmented_accuracy=98.6%，平均 99.05%。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 导出 baseline / augmented 两模型 bundle；权重未提交。
