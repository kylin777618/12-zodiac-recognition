# 模型权重

权重文件体积较大，不提交进 git 历史，统一通过 GitHub Releases 分发。下载后把 `.pth` 放到本目录（`models/`）即可。

> **最终识别模型：`resnet50_best.pth`（ResNet50）**——验证 Acc 92.33%、测试 Acc 91.33%、macro F1 91.35%，为三个模型中最高；Demo/识别默认加载该权重。

## Release `models-v1`

下载地址：<https://github.com/kylin777618/12-zodiac-recognition/releases/tag/models-v1>

| 文件 | 模型 | 参数/阶段 | 验证 Acc | 测试 Acc | macro F1 | SHA256 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `baseline_cnn_best.pth` | 自建 4 层 CNN | full（早停于第 20 轮，最佳第 15 轮） | 42.00% | 43.67% | 42.80% | `9fdf0b9bc85bcb5644724a726046170d5e49c242f4838c6865a36eeef8628828` |
| `vgg16_best.pth` | VGG16 迁移 | head，第 1 轮 | 87.00% | 86.33% | 86.24% | `ac95f72348484369bf95279ee28b2b8cc20fa1ab011eba8600cdc1bbddd8e6bb` |
| `resnet50_best.pth` | ResNet50 迁移 | finetune，第 2 轮 | 92.33% | 91.33% | 91.35% | `7ad33a919376336c7716a11823a1ac5a6edfefb270dc2c88d55ad148a59954db` |

权重内含 `state_dict`、类别顺序、归一化参数、最佳阶段等元数据，加载方式见 [成员 D 交接说明](../docs/成员D_交接说明.md)。

## 自建基线

`baseline_cnn_best.pth` 已加入 Release `models-v1`。加载方式：

```python
import torch
from src.models import build_model

checkpoint = torch.load("models/baseline_cnn_best.pth", map_location="cpu", weights_only=False)
model = build_model("baseline_cnn", num_classes=12, pretrained=False)
model.load_state_dict(checkpoint["state_dict"])
```

基线结构、训练设置与结果见 [成员 C 报告稿](../docs/成员C_报告稿.md)。

## 消融实验权重（`models/ablations/`）

下表三个文件同样在 Release `models-v1` 中，下载后放到 `models/ablations/`：

| 文件 | 说明 | 测试 Acc | macro F1 |
| --- | --- | ---: | ---: |
| `resnet50_T07_head.pth` | A1/A2/A3 共同使用的 T07 分类头初始化（按 D 的 tune.py 同种子重生成） | 验证 94.33% / 测试 92.00% | — |
| `resnet50_a2_noaug_best.pth` | A2 去增强 | 90.00% | 90.19% |
| `resnet50_a3_head_best.pth` | A3 不微调（只冻结训头部） | 89.00% | 89.11% |

完整对照与日志见 [消融实验.csv](../results/消融实验.csv) 和 [成员 E 报告稿](../docs/成员E_报告稿.md)。

## 验证权重

```bash
python scripts/check_member_d_weights.py
python scripts/check_baseline_weight.py
```

应依次输出两个迁移模型和基线的“权重加载及推理通过”，并核对上表中的验证/测试指标。
