# B01 前馈神经网络实现

## 题目任务
实现 4→16→8→3 前馈神经网络，在 Iris 固定划分（120 训练 / 30 测试）上训练与评估；补全 FeedForwardNN 与单 batch 训练五步。

## 实现要点
Linear(4,16)-ReLU-Linear(16,8)-ReLU-Linear(8,3)；CrossEntropyLoss + Adam（lr=0.01，batch=16，100 epoch）；导出 state_dict。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 100 分；test_accuracy=100%，n_test=30。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 需要本地训练并导出 model.pt；权重未随仓库提交。
