# B06 LSTM文本生成

## 题目任务
在 Tiny Shakespeare 上实现字符级 LSTM 文本生成并训练。

## 实现要点
Embedding(62,64) + LSTM(64,128,batch_first=True) + Linear(128,62)；CrossEntropy + Adam；生成时取最后位置 logits/temperature 后采样；10 epoch。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 51.67 分；下一字符准确率 51.67%（62 类）。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 权重含 char_to_idx / idx_to_char metadata；该题指标为字符级 Top-1 准确率，50 分档属正常口径。
