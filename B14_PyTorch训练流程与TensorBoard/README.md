# B14 PyTorch训练流程与TensorBoard

## 题目任务
完成 MNIST CNN 的训练流程，并用 TensorBoard 记录训练信息。

## 实现要点
3 层卷积网络；CrossEntropy + Adam；10 epoch；TensorBoard 记录标量、参数直方图和 add_images。

## 运行
```bash
python student.py --device cpu
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 99.09 分；隐藏 10000 测试准确率 99.09%。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 需要 tensorboard；权重未提交。
