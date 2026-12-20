# B11 GCN节点分类

## 题目任务
在 Cora 引用网络上实现两层 GCN 节点分类（1433→16→7）。

## 实现要点
GraphConvolution 传播 + ReLU + Dropout；本地只保留 60% 节点标签，使用自训练伪标签 + 5 折交叉验证；train_final.py 两阶段各 60 epoch。

## 运行
```bash
python train_final.py --seed 42 --out-dir results_final
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 87.2928 分；test_accuracy=87.29%（测试节点 543）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 权重未提交；Cora 数据由平台学生本地实验包提供。
