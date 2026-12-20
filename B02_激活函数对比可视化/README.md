# B02 激活函数对比可视化

## 题目任务
手写 Sigmoid、Tanh、ReLU、LeakyReLU 及自动求导梯度，并与解析参考对照、绘制曲线。

## 实现要点
仅使用 torch.exp / torch.where 等基本算子；ReLU 在 0 处梯度取 0，LeakyReLU 的 alpha=0.01；autograd 求梯度。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 100 分；8/8 检查项通过，容差 1e-4。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 无需权重。
