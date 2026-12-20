# B08 GAN训练稳定性对比

## 题目任务
对比 Vanilla、Label Smoothing、Gradient Penalty 三种 GAN 训练策略。

## 实现要点
MLP GAN；Label Smoothing 将真实标签乘以 0.9；Gradient Penalty 计算 (‖∇D‖₂−1)² 的均值；GP 分支另用 weight=0.1 重训 50 epoch。

## 运行
```bash
python student.py --device cpu；GP 分支：python train_gp_fix.py --weight 0.1 --epochs 50
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 52.06 分；mean_quality=0.5206（Vanilla 0.5216 / Label Smoothing 0.5281 / GP 0.5120）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 导出 6 个模型（3 个 G + 3 个 D）bundle；权重未提交。
