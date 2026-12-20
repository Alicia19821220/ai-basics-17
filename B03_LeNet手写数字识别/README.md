# B03 LeNet手写数字识别

## 题目任务
实现 LeNet（features/classifier）并在 MNIST 上训练与评估。

## 实现要点
Conv2d(1,6,5,padding=2)-ReLU-MaxPool2d(2,2)-Conv2d(6,16,5)-ReLU-MaxPool2d(2,2)；400-120-84-10 分类头；CrossEntropy + Adam；25 epoch。

## 运行
```bash
python student.py --device cpu --epochs 25
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 96.7 分；隐藏 2000 测试准确率 96.7%。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 需要权重；MNIST 数据由平台学生本地实验包提供。
