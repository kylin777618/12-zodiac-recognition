# 成员 D → 成员 E 交接包

本包用于成员 E 的统一评估、混淆矩阵、曲线和错误分析，**不含答辩/演讲稿**，也不需要 3000 张数据集即可检查权重加载。正式重评测试集时才需要仓库中的 `data/` 和 `data/split.json`。

## 当前正式结果

| 模型 | 最佳验证 Acc | 测试 Acc | macro P | macro R | macro F1 | 最佳权重阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| VGG16 | 87.00% | 86.33% | 86.93% | 86.33% | 86.24% | head，第 1 轮 |
| ResNet50 | 92.33% | 91.33% | 91.71% | 91.33% | 91.35% | finetune，第 2 轮 |

**当前最高测试 Acc 是 ResNet50 的 91.33%。** 上表是启用训练增强后的正式两阶段训练结果；调参 CSV 中 VGG16 86.67%、ResNet50 92.00% 的测试 Acc 属于冻结特征缓存实验，两套数字不要混用。

## 目录内容

- `models/vgg16_best.pth`、`models/resnet50_best.pth`：E 应使用的两个最终完整权重。
- `results/logs/`：24 组调参日志和最终两阶段训练日志、summary。
- `results/调参记录.csv`、`results/表3_调参记录.md`：每个模型 12 组，共 24 行。
- `results/最优配置.json`：调参最优组合、最终权重 SHA256 和正式指标。
- `results/vgg16_curve.png`、`results/resnet50_curve.png`：正式两阶段训练曲线。
- `docs/模型对比总表.md`：已回填 D 的两个模型行，供 E/组长核对。
- `src/`：加载权重、数据预处理和指标计算所依赖的 D 侧代码。

本包不重复携带 343 MB 的逐组分类头权重；每行调参均有对应 JSONL 日志，最终评估只需要 `models/` 中两个完整权重。

## 使用方法

### 1. 放入现有仓库

把本目录**里面的内容**复制到仓库根目录，保持 `models/`、`results/`、`src/` 等路径不变。不要覆盖成员 E 已完成的 `src/evaluate.py`。

### 2. 先检查两个权重（不需要数据集）

```bash
python scripts/check_member_d_weights.py
```

应看到两个模型均“权重加载及推理通过”，并打印上表中的验证 Acc、测试 Acc 和 macro F1。

### 3. 在 E 的评估代码中加载

```python
import torch
from src.models import build_model

checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
model = build_model(
    checkpoint["model"],
    num_classes=12,
    pretrained=False,
    activation=checkpoint["activation"],
)
model.load_state_dict(checkpoint["state_dict"], strict=True)
model.eval()
```

权重内的 `classes` 已固定为 `rat, ox, tiger, rabbit, dragon, snake, horse, goat, monkey, rooster, dog, pig`。评估预处理为 `Resize(256) → CenterCrop(224) → ToTensor → ImageNet Normalize`，可直接调用 `src.data.build_transforms(cfg, train=False)`。输出是 12 个 logits，评估取 `argmax`，不要再加 Softmax 计算类别。

### 4. 统一评估与回填

E 完成 `src/evaluate.py` 后，对两个权重使用同一 `data/split.json` 的测试集，导出 `results/模型对比.csv`，再生成混淆矩阵和错误案例。最终对比请使用本 README 的“正式结果”，调参表仅用于说明超参搜索过程。VGG16 微调验证 Acc 从 87.00% 降至 84.33%，所以最佳权重是冻结阶段；ResNet50 微调后由 90.33% 升至 92.33%，所以最佳权重是微调阶段。
