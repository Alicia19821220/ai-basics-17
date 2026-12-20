# B10 DQN CartPole

## 题目任务
实现 DQN 在 CartPole 环境中的动作选择、目标网络与 TD 更新。

## 实现要点
ε-greedy、经验回放、目标网络、gather 取动作 Q、MSE 损失；600 epoch + train_imitation.py 规则控制器监督补强。

## 运行
```bash
python student.py；python train_imitation.py
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 100 分；mean_reward=500（20 回合）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 需要 gymnasium；权重未提交。
