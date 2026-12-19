# 四.3 模型与算法：自建 4 层 CNN 基线（成员 C）

## 1. 基线网络结构

本项目基线为自建的 4 层卷积神经网络 `BaselineCNN`，输入为 224×224 的 RGB 图像，输出 12 个 logits（不加 Softmax，训练时使用 `CrossEntropyLoss`）。

| 阶段 | 配置 | 输出尺寸 |
| --- | --- | --- |
| 输入 | RGB，ImageNet 均值方差归一化 | 3×224×224 |
| Conv1 | 3×3 卷积，32 通道 + BN + ReLU + 2×2 最大池化 | 32×112×112 |
| Conv2 | 3×3 卷积，64 通道 + BN + ReLU + 2×2 最大池化 | 64×56×56 |
| Conv3 | 3×3 卷积，128 通道 + BN + ReLU + 2×2 最大池化 | 128×28×28 |
| Conv4 | 3×3 卷积，256 通道 + BN + ReLU + 2×2 最大池化 | 256×14×14 |
| 池化 | 全局平均池化（GAP） | 256×1×1 |
| 分类头 | Flatten → FC 256 → ReLU → Dropout 0.5 → FC 12 | 12 |

总参数量为 **457,772（约 0.46 M）**。4 个卷积块交替完成“局部特征提取—非线性—下采样”，全局平均池化把每个通道压成一个数，再进入 256 维全连接层；相比直接把 256×14×14 展平（5 万余维）接全连接层，GAP 显著减少了参数量，也降低了小样本下的过拟合风险。Dropout 只在分类头使用，推理时关闭。

![图 4 自建 4 层 CNN 基线结构示意图](../results/fig4_baseline_arch.png)

## 2. 训练设置与可复现性

- **数据**：使用 B 的 `data/split.json`（不重新划分），训练 2400 / 验证 300 / 测试 300；输入 224×224。
- **增强**：仅训练集使用随机裁剪（scale 0.7–1.0）、水平翻转、±15° 旋转与颜色扰动；验证/测试只做 Resize(256) + CenterCrop(224) + 归一化。
- **优化**：CrossEntropyLoss；Adam，学习率 3e-4，weight decay 1e-4；cosine 调度；batch size 32；最多 30 轮，早停 patience=5，随机种子 42。本次因验证集连续 5 轮未提升，实际在第 20 轮早停，最佳权重取第 15 轮。
- **模型选择**：每轮在验证集上评估，按验证准确率保存 `models/baseline_cnn_best.pth`（并列时比较验证 loss）；训练结束后才在测试集上评估一次。
- **命令**：`python -m src.train --model baseline_cnn --epochs 30 --tag c-baseline --workers 4`
- **产物**：权重 `models/baseline_cnn_best.pth`、训练日志 `results/logs/baseline_cnn_c-baseline_*.jsonl`、summary、训练曲线 `results/baseline_cnn_curve.png`。权重通过 Release `models-v1` 分发（见 `models/README.md`）。

## 3. 基线结果

| 模型 | 最佳轮次 | 最佳验证 Acc | 测试 Acc | macro P | macro R | macro F1 | 训练时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_cnn | 15 | 42.00% | 43.67% | 44.41% | 43.67% | 42.80% | 24.68 min（20 轮） |

基线从随机初始化开始训练，不使用 ImageNet 预训练权重。与成员 D 的两个迁移模型（VGG16 测试 86.33%、ResNet50 测试 91.33%）相比，基线在同一划分上的测试 Acc 分别低 42.66 和 47.66 个百分点；该差距会在第 5 棒的模型对比与 A4（自建 CNN、无迁移）消融中引用。需要说明的是，D 的最终迁移模型使用预训练权重并只训练 2 轮（调参阶段 12 轮），基线为随机初始化训练 20 轮后早停，训练预算与是否使用预训练均不同，因此差距不能全部归因于迁移学习，报告中应分开讨论。

## 4. 局限

1. 4 层 CNN 的容量有限，且没有预训练特征，训练轮数、数据规模和图像来源混杂都会限制最终准确率；
2. 本次基线在 CPU 环境训练（见 `results/环境表.md`），未记录显存占用；单轮耗时与总时长来自训练日志，可在有 CUDA 的机器上按同一命令复跑；
3. 测试集仅在最后评估一次，没有用测试集调参。

---

# 五.1 实验环境

实验环境表由 `python scripts/check_env.py` 生成，保存在 [results/环境表.md](../results/环境表.md)，全部依赖版本锁定在 [requirements.lock.txt](../requirements.lock.txt)。

- 训练主机：Intel Core i7-13700H（14 核 / 20 线程），16 GB 内存；本机有 NVIDIA GeForce RTX 4060 Laptop GPU（8 GB），但本次基线使用 CPU 版 PyTorch，因此训练实际运行在 CPU 上。
- Python 3.12.3；PyTorch 2.12.1+cpu；torchvision 0.27.1+cpu；Windows 11。
- 基线参数量 0.46 M；20 轮平均单轮耗时约 73.2 秒（范围 71–77 秒）；总训练时长约 24.68 分钟（1481 秒，含最后测试评估，来自训练日志）；未使用显存。
