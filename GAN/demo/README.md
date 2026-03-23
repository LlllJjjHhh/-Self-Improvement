# GAN (Generative Adversarial Network) 演示项目

这是一个简单的 GAN 实现，用于生成 MNIST 手写数字。

## 什么是 GAN？

生成对抗网络（Generative Adversarial Network，GAN）是一种深度学习生成模型，由 Ian Goodfellow 在 2014 年提出。

### 核心思想

GAN 由两个神经网络组成：

1. **生成器 (Generator)**：学习真实数据的分布，生成假样本
2. **判别器 (Discriminator)**：判断一个样本是真实的还是生成的

两个网络互相博弈，最终生成器可以生成以假乱真的样本。

```
          真实样本              生成样本
             │                     │
             ▼                     ▼
          ┌──────────┐        ┌──────────┐
          │ 判别器 D │ ←────── │ 生成器 G │
          └────┬─────┘        └────▲─────┘
               │ 判别结果            │
               └────────→ 梯度更新 ──┘
```

### 博弈过程

- 生成器目标：尽量骗过判别器
- 判别器目标：尽量不被生成器骗过
- 均衡点：生成器完全学到真实数据分布，判别器只能随机猜测（准确率 50%）

## 项目结构

```
GAN/
├── README.md           # 本文件
├── gan.py              # GAN 模型定义
├── train.py            # 训练脚本
├── inference.py        # 生成样本推理
├── utils.py            # 工具函数
└── requirements.txt   # 依赖
```

## 快速开始

```bash
pip install -r requirements.txt
python train.py  # 训练
python inference.py  # 生成样本
```

## 依赖

- PyTorch
- torchvision
- matplotlib
- numpy

## 结果

训练完成后，生成器可以生成类似 MNIST 的手写数字。
