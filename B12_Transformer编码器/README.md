# B12 Transformer编码器

## 题目任务
实现 Transformer 编码器并在 AG News 上完成 4 分类。

## 实现要点
Token/Position Embedding + 2 层 4 头 Encoder + mean pooling + Linear(128,4)；train_b12.py 中 Adam + CosineAnnealingLR，6 epoch。

## 运行
```bash
python train_b12.py --epochs 6 --batch-size 64 --lr 1e-3 --threads 16 --out-dir results_baseline
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 90.5132 分；test_accuracy=90.51%，vocab_size=42254。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 导出需要 vocab metadata；AG News 数据由平台学生本地实验包提供。
