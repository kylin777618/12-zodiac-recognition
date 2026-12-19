# -*- coding: utf-8 -*-
"""模型工厂 —— C 的自建基线与 D 的 VGG16 / ResNet50 迁移模型。

对外契约：
    build_model(name, num_classes=12, pretrained=True, activation="relu")
    freeze_backbone(model, n_layers=0) -> int

``n_layers`` 按骨干阶段计数：0 表示全解冻；迁移模型有 5 个阶段，5 表示
冻结整个骨干、只训练分类头；3 表示冻结前三个阶段、解冻后两个阶段。
输出层不加 Softmax，训练时使用 CrossEntropyLoss。
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def _activation(name: str) -> nn.Module:
    """创建分类头激活函数；leaky_relu 使用常用负半轴斜率 0.01。"""
    key = name.lower()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01, inplace=True)
    raise ValueError(f"不支持的激活函数：{name}；可选 relu / leaky_relu")


class BaselineCNN(nn.Module):
    """4 个 Conv-BN-ReLU-MaxPool 块，全连接 256，Dropout 0.5。"""

    def __init__(self, num_classes: int = 12):
        super().__init__()
        channels = (32, 64, 128, 256)
        blocks = []
        in_channels = 3
        for out_channels in channels:
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        self.model_name = "baseline_cnn"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def _vgg16(num_classes: int, pretrained: bool, activation: str) -> nn.Module:
    weights = models.VGG16_Weights.DEFAULT if pretrained else None
    model = models.vgg16(weights=weights)
    # 不保留原版 4096 维双层感知机，降低小样本任务的过拟合与显存压力。
    model.classifier = nn.Sequential(
        nn.Linear(25088, 256),
        _activation(activation),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )
    model.model_name = "vgg16"
    return model


def _resnet50(num_classes: int, pretrained: bool, activation: str) -> nn.Module:
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    # torchvision 的 avgpool 即 GAP；这里只替换 fc，其余骨干保持 ImageNet 结构。
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512),
        _activation(activation),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )
    model.model_name = "resnet50"
    return model


def build_model(
    name: str,
    num_classes: int = 12,
    pretrained: bool = True,
    activation: str = "relu",
) -> nn.Module:
    """按统一名称构建模型，输出形状为 ``(batch, num_classes)``。"""
    key = name.lower()
    if key == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if key == "vgg16":
        return _vgg16(num_classes, pretrained, activation)
    if key == "resnet50":
        return _resnet50(num_classes, pretrained, activation)
    raise ValueError(f"未知模型：{name}；可选 baseline_cnn / vgg16 / resnet50")


def _backbone_stages(model: nn.Module) -> list[nn.Module]:
    """返回五个可独立冻结的骨干阶段，分类头不在其中。"""
    name = getattr(model, "model_name", "")
    if name == "vgg16":
        stages = []
        current = []
        for layer in model.features:
            current.append(layer)
            if isinstance(layer, nn.MaxPool2d):
                stages.append(nn.Sequential(*current))
                current = []
        return stages
    if name == "resnet50":
        return [
            nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool),
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        ]
    if name == "baseline_cnn":
        return [model.features[i:i + 4] for i in range(0, len(model.features), 4)]
    raise ValueError(f"模型未声明 model_name，无法确定冻结策略：{type(model).__name__}")


def freeze_backbone(model: nn.Module, n_layers: int = 0) -> int:
    """冻结前 ``n_layers`` 个骨干阶段并返回实际冻结参数量。

    分类头始终保持可训练。0 为全解冻；迁移模型传 5 可冻结整个骨干，
    传 3 则保留后两个阶段用于低学习率微调。
    """
    stages = _backbone_stages(model)
    if not isinstance(n_layers, int) or not 0 <= n_layers <= len(stages):
        raise ValueError(f"n_layers 必须是 0..{len(stages)} 的整数，收到 {n_layers}")

    for param in model.parameters():
        param.requires_grad = True
    frozen = 0
    for stage in stages[:n_layers]:
        for param in stage.parameters():
            if param.requires_grad:
                frozen += param.numel()
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"freeze_stages={n_layers}/{len(stages)}  "
        f"frozen_params(M)={frozen / 1e6:.2f}  trainable_params(M)={trainable / 1e6:.2f}",
        flush=True,
    )
    return frozen


def extract_backbone_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """提取与分类头输入完全一致的冻结特征，供快速调参使用。"""
    name = getattr(model, "model_name", "")
    if name == "vgg16":
        return torch.flatten(model.avgpool(model.features(x)), 1)
    if name == "resnet50":
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        return torch.flatten(model.avgpool(x), 1)
    raise ValueError("特征缓存只用于 vgg16 / resnet50")


def classifier_head(model: nn.Module) -> nn.Module:
    """取得可独立训练的分类头。"""
    name = getattr(model, "model_name", "")
    if name == "vgg16":
        return model.classifier
    if name == "resnet50":
        return model.fc
    raise ValueError("分类头独立训练只用于 vgg16 / resnet50")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """返回（总参数量，可训练参数量）。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
