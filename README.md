# 人工智能基础 · AI-SEC 基础题库 17 题

本项目归档《人工智能基础》课程在 AI-SEC 教学平台（https://www.rgznaq.com/）完成的基础题库 B01–B17 的提交代码、训练/导出脚本与复现说明。仓库只包含代码和文档；平台数据、题面正文、账号凭据与大权重不随仓库分发。

## 题目与结果

| 题号 | 题目 | 任务类型 | 权重 | 平台得分 | 关键实现 |
| --- | --- | --- | --- | --- | --- |
| B01 | 前馈神经网络实现 | 代码/模型 | 需要 | 平台 100 分 | Linear(4,16)-ReLU-Linear(16,8)-ReLU-Linear(8,3) |
| B02 | 激活函数对比可视化 | 代码/算法 | 无需 | 平台 100 分 | 仅使用 torch.exp / torch.where 等基本算子 |
| B03 | LeNet手写数字识别 | 代码/模型 | 需要 | 平台 96.7 分 | Conv2d(1,6,5,padding=2)-ReLU-MaxPool2d(2,2)-Conv2d(6,16,5)-ReLU-MaxPool2d(2,2) |
| B04 | 预训练目标检测模型推理 | 代码/算法 | 无需 | 平台 100 分 | torch.inference_mode 前向 |
| B05 | 基础RNN实现 | 代码/模型 | 需要 | 平台 90.75 分 | nn.RNN(1,64,batch_first=True) + Linear(64,2)，取 hidden[-1] |
| B06 | LSTM文本生成 | 代码/模型 | 需要 | 平台 51.67 分 | Embedding(62,64) + LSTM(64,128,batch_first=True) + Linear(128,62) |
| B07 | DCGAN图像生成 | 代码/模型 | 需要 | 平台 51.96 分 | G：ConvTranspose2d 上采样 + BatchNorm + ReLU + Tanh |
| B08 | GAN训练稳定性对比 | 代码/模型 | 需要 | 平台 52.06 分 | MLP GAN |
| B09 | Q-Learning走迷宫 | 代码/模型 | 需要 | 平台 100 分 | ε-greedy 动作选择、终止/非终止 Bellman 更新、ε 衰减 |
| B10 | DQN CartPole | 代码/模型 | 需要 | 平台 100 分 | ε-greedy、经验回放、目标网络、gather 取动作 Q、MSE 损失 |
| B11 | GCN节点分类 | 代码/模型 | 需要 | 平台 87.2928 分 | GraphConvolution 传播 + ReLU + Dropout |
| B12 | Transformer编码器 | 代码/模型 | 需要 | 平台 90.5132 分 | Token/Position Embedding + 2 层 4 头 Encoder + mean pooling + Linear(128,4) |
| B13 | 多头注意力可视化 | 代码/算法 | 无需 | 平台 100 分 | Q/K/V 线性映射 |
| B14 | PyTorch训练流程与TensorBoard | 代码/模型 | 需要 | 平台 99.09 分 | 3 层卷积网络 |
| B15 | 数据增强对比 | 代码/模型 | 需要 | 平台 99.05 分 | RandomAffine(±10°, ±0.1, 0.90~1.10) + ToTensor + Normalize |
| B16 | 经典CNN图像分类架构对比 | 代码/模型 | 需要 | 平台 97.45 分 | 按 MNIST 输入的 LeNet / AlexNetMini / VGGNetMini 结构 |
| B17 | 预训练BERT微调 | 代码/模型 | 需要 | 平台 91.3086 分 | BertModel + Dropout(0.3) + Linear(768,4)，取 pooler_output |

> B06、B07、B08 分别是字符级 Top-1 准确率与 GAN 复合质量指标，平台 successThreshold=0.5，50 分档为正常口径；其余为分类/准确率类任务。完整指标见各题 `提交结果.json` 与 `results.csv`。

## 目录结构

```
ai-basics-17/
├── README.md
├── requirements.txt
├── results.csv
├── tools/
│   ├── local_train_basic.py   # 各题结果导出为 model.pt
│   └── export_weights.py
├── B01_前馈神经网络实现/
├── B02_激活函数对比可视化/
├── B03_LeNet手写数字识别/
├── B04_预训练目标检测模型推理/
├── B05_基础RNN实现/
├── B06_LSTM文本生成/
├── B07_DCGAN图像生成/
├── B08_GAN训练稳定性对比/
├── B09_Q-Learning走迷宫/
├── B10_DQN-CartPole/
├── B11_GCN节点分类/
├── B12_Transformer编码器/
├── B13_多头注意力可视化/
├── B14_PyTorch训练流程与TensorBoard/
├── B15_数据增强对比/
├── B16_经典CNN图像分类架构对比/
├── B17_预训练BERT微调/
```

每个题目目录包含 `student.py`（平台提交的单文件实现）、`README.md`（任务、实现要点、运行、结果）和 `提交结果.json`；B07/B08/B10/B11/B12/B17 另含对应的额外训练脚本。

## 环境依赖

- Python 3.14.2；CPU 训练（无 GPU）。
- 实测版本：torch 2.14.1+cpu、torchvision 0.29.2+cpu、numpy 2.4.1、pandas 3.0.0、matplotlib 3.10.8、scikit-learn 1.8.0、Pillow 12.1.0、networkx 3.6.1、transformers 4.57.1、tokenizers 0.22.2、safetensors 0.7.0、huggingface_hub 0.36.0。
- 通用依赖见 `requirements.txt`；B10 需 `gymnasium`，B14 需 `tensorboard`。
- B04 需要 COCO 预训练 Faster R-CNN 权重（首次运行下载约 175MB）；B17 需要 `bert-base-uncased`（约 440MB，可用 `B17_预训练BERT微调/download_bert.py` 经 hf-mirror 下载）。

## 运行步骤

1. 克隆本仓库。
2. 创建 Python 环境并安装依赖：`pip install -r requirements.txt`。
3. 从 AI-SEC 平台下载对应题目的“学生本地实验包”并解压；用本仓库对应目录的 `student.py` 覆盖实验包里的模板，保证 `dataset.py` 与 `data/` 位于运行目录。
4. 在题目目录运行（CPU）：
   ```bash
   python student.py --device cpu
   ```
   各题参数与额外步骤见该题目录 `README.md`。
5. 需要权重的题目，用平台提供的 `local_train_basic.py` 导出：
   ```bash
   python local_train_basic.py --problem B01 --out model.pt
   ```
   工具副本在 `tools/`。B05 需先把 `results/rnn_model.pth` 复制为 `results/model.pth`。
6. B17 的精确训练配置：`B17_预训练BERT微调/README.md`（8000 条、2 epoch、max_len=128、batch=16、lr=2e-5，使用 `train_b17.py`）。

## 开源地址

- GitHub：本仓库（Public；仓库地址即本页地址）
- 项目名称：人工智能基础
- 默认分支：`main`

> 权重文件较大，未提交到 Git（B17 的 `model.pt` 约 438MB，超过 GitHub 单文件 100MB 限制）。可参考各题 `README.md` 在本地训练/导出，或用 Release/Git LFS 分发。

## 问题与改进

- **大权重分发**：B17 模型约 438MB，GitHub 普通仓库不能直接提交；改进方向：GitHub Releases、Git LFS 或提供训练脚本自动重建。
- **数据可得性**：平台实验包中的 `dataset.py` 与部分数据不在仓库内；改进方向：提供数据下载脚本/校验和，或引用公开数据集。
- **训练时间**：CPU 上 B07/B08/B17 较慢（分别约 1 小时级/40 分钟级）；改进方向：GPU、混合精度、更小批量与缓存。
- **指标口径**：B06/B07/B08 的分数受平台指标定义影响（字符级准确率、教师 D、学生 D 与多样性复合），50 分档不代表代码错误；改进方向：增加训练轮数/数据或换更强生成模型。
- **依赖环境**：部分题目依赖平台预置的 `dataset.py` 与预训练权重；改进方向：固定依赖版本、提供一键环境脚本与离线权重镜像。
- **覆盖范围**：目前完成基础题 B01–B17，尚未覆盖对抗题；后续可扩展。

## 数据、题面与致谢

- 题目、模板、实验包与评测平台：AI-SEC | AI安全教学实验平台（https://www.rgznaq.com/）。
- 代码以课程平台提供的单文件模板为基础补全，部分实现参考了平台题解/课程资料；仓库用于课程学习与复现交流，题目和平台材料的版权归原平台/课程所有。
- 第三方库版权归各自作者（PyTorch、torchvision、Transformers 等），使用遵循各自许可证。
