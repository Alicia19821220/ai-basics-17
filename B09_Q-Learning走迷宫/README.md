# B09 Q-Learning走迷宫

## 题目任务
12×12 网格 maze 上实现表格型 Q-Learning（144×4 Q 表）。

## 实现要点
ε-greedy 动作选择、终止/非终止 Bellman 更新、ε 衰减；α=0.1，γ=0.95，2000 episodes。

## 运行
```bash
python student.py
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 100 分；success=1，steps=22（BFS 最短路 22）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 导出 q_table.npy → tensor-v1；权重未提交。
