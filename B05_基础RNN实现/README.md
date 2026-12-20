# B05 基础RNN实现

## 题目任务
实现 RNNClassifier，判断长度 20 的数字序列是否包含模式 [7,5]。

## 实现要点
nn.RNN(1,64,batch_first=True) + Linear(64,2)，取 hidden[-1]；CrossEntropy + Adam + 梯度裁剪 1.0；30 epoch。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 90.75 分；隐藏 2000 测试准确率 90.75%。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- student.py 保存 results/rnn_model.pth；导出前复制为 results/model.pth，再运行 local_train_basic.py。
