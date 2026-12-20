# B07 DCGAN图像生成

## 题目任务
实现 DCGAN 的 Generator / Discriminator，并在 MNIST 上完成对抗训练。

## 实现要点
G：ConvTranspose2d 上采样 + BatchNorm + ReLU + Tanh；D：Conv2d 下采样 + LeakyReLU + Sigmoid；BCE 对抗训练 20 epoch。

## 运行
```bash
python student.py --device cpu；随后可运行 python finetune_d.py --epochs 6 --lr 2e-4 --threads 4 强化 D
```

> 运行前需准备课程平台该题的“学生本地实验包”（提供 `dataset.py` 与 `data/`），并用本目录 `student.py` 替换实验包中的模板；具体路径以平台实验包为准。

## 实验结果
- 平台 51.96 分；teacher_D_confidence=0.544，student_D_balanced_accuracy=0.5723，diversity_proxy=0.3794。
- 平台状态：completed；完整指标见 `提交结果.json`。

## 备注
- 导出 G/D 两模型 bundle；权重未提交。
