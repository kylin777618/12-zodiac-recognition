# 模型权重

权重文件体积较大，不提交进 git 历史，统一通过 GitHub Releases 分发。下载后把 `.pth` 放到本目录（`models/`）即可。

## Release `models-v1`

下载地址：<https://github.com/kylin777618/12-zodiac-recognition/releases/tag/models-v1>

| 文件 | 模型 | 参数/阶段 | 验证 Acc | 测试 Acc | macro F1 | SHA256 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `vgg16_best.pth` | VGG16 迁移 | head，第 1 轮 | 87.00% | 86.33% | 86.24% | `ac95f72348484369bf95279ee28b2b8cc20fa1ab011eba8600cdc1bbddd8e6bb` |
| `resnet50_best.pth` | ResNet50 迁移 | finetune，第 2 轮 | 92.33% | 91.33% | 91.35% | `7ad33a919376336c7716a11823a1ac5a6edfefb270dc2c88d55ad148a59954db` |

权重内含 `state_dict`、类别顺序、归一化参数、最佳阶段等元数据，加载方式见 [成员 D 交接说明](../docs/成员D_交接说明.md)。

## 自建基线

`baseline_cnn_best.pth` 属于成员 C 的交付物，目前待补；训练完成后会加入同一个 Release。

## 验证两个迁移权重

```bash
python scripts/check_member_d_weights.py
```

应输出两个模型“权重加载及推理通过”，并核对上表中的验证/测试指标。
