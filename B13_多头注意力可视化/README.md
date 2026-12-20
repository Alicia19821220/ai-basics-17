# B13 多头注意力可视化

## 题目任务
实现 MultiHeadAttention 并输出注意力矩阵做可视化。

## 实现要点
Q/K/V 线性映射；[B,L,E]→[B,H,L,D_head] 多头拆分；scores=QKᵀ/√d_head 后 softmax；合并并做输出映射。

## 运行
```bash
python student.py
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 100 分；5/5 检查项通过（output/attention shape、match、行和）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 无需权重。
