# B17 预训练BERT微调

## 题目任务
微调 bert-base-uncased 完成 AG News 4 分类。

## 实现要点
BertModel + Dropout(0.3) + Linear(768,4)，取 pooler_output；8000 条训练、2 epoch、max_len=128、batch=16、lr=2e-5、AdamW + warmup；train_b17.py 使用动态 padding 与长度分桶。

## 运行
```bash
python download_bert.py；之后在 submission/ 目录运行：python ../train_b17.py --max-train-samples 8000 --test-size 1000 --epochs 2 --batch-size 16 --lr 2e-5 --max-len 128 --threads 16 --out-dir results
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 91.3086 分；test_accuracy=91.31%（固定随机 1024 子集）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 需要先在本地准备 bert-base-uncased（约 440MB）；权重未提交。
