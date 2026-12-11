# -*- coding: utf-8 -*-
"""数据模块 —— 负责人：B（数据工程）

对外契约（其他模块只依赖这三个函数，签名不要改）：
    build_transforms(cfg, train: bool)        -> torchvision.transforms.Compose
    build_datasets(cfg)                       -> (train_ds, val_ds, test_ds)
    build_loaders(cfg)                        -> (train_loader, val_loader, test_loader)

三条铁律（见 docs/统一技术口径.md）：
1. 必须读 data/split.json，禁止各人自己重新随机划分 —— 各划各的，测试集就泄漏了；
2. 增强只作用于训练集；验证/测试只做 resize + 归一化；
3. DataLoader 要能 shuffle 训练集、固定 seed，保证重跑一致。

给 E 的消融留了开关（不传第三个参数时读 configs/base.yaml 的 data.augment）：
    build_transforms(cfg, train=True, augment=False)   # 关掉增强，消融 A2

自检（不训练，只验证配置与读取）：
    python -m src.data
"""

from __future__ import annotations

import json
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# 仓库根目录（src 的上一级）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- 路径
def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def data_root(cfg: dict) -> str:
    return _abs(cfg["data"]["root"])


def split_path(cfg: dict) -> str:
    return _abs(cfg["data"]["split_file"])


# ---------------------------------------------------------------- 预处理 / 增强
def build_transforms(cfg: dict, train: bool, augment: bool | None = None):
    """训练集：随机裁剪 + 翻转 + 旋转 + 色彩抖动；验证/测试：只缩放 + 中心裁剪。

    为什么这么选（答辩第 2 棒会被问）：
    - RandomResizedCrop(scale=0.7~1.0)：主体大小不一，模拟不同拍摄距离；
    - 水平翻转：生肖没有左右语义，翻了还是同一类，相当于免费扩一倍数据；
    - ±15° 旋转：拍摄角度差异；
    - ColorJitter：网上图片白平衡/色温很乱，抖动让模型别依赖颜色。
    不做大角度旋转和强透视：会把主体切掉、破坏类别语义。
    """
    size = int(cfg["data"].get("img_size", 224))
    if augment is None:
        augment = bool(cfg["data"].get("augment", True))

    if train and augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    # 验证/测试，以及「无增强」的消融实验，都走这条
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------- 数据集
class ZodiacDataset(Dataset):
    """按 split.json 的条目读图。

    条目形如 {"path": "train/rat/rat_0001.jpg", "label": 0, "class": "rat"}，
    path 相对 data/ 目录，所以要和 data_root 拼起来。
    """

    def __init__(self, items: list[dict], root: str, transform=None):
        self.items = items
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        path = os.path.join(self.root, item["path"])
        try:
            img = Image.open(path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"找不到图片：{path}\n数据没放到 data/ 下？见 data/README.md"
            ) from None
        if self.transform is not None:
            img = self.transform(img)
        return img, int(item["label"])


def load_split(cfg: dict) -> dict:
    """读 split.json，顺手核对类别数与样本数，出错时给能看懂的提示。"""
    p = split_path(cfg)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"没有划分文件：{p}\n"
            f"这是 B（数据工程）的交付物，不要自己重划；先找 B 要 data/split.json。"
        )
    with open(p, "r", encoding="utf-8") as f:
        split = json.load(f)

    n_cls = int(cfg["train"]["num_classes"])
    classes = list(cfg["data"]["classes"])
    if len(classes) != n_cls:
        raise ValueError(f"类别数不一致：data.classes={len(classes)} vs train.num_classes={n_cls}")
    if len(split.get("classes", [])) != n_cls:
        raise ValueError(f"split.json 的类别数是 {len(split.get('classes', []))}，"
                         f"和 base.yaml 的 {n_cls} 不一致")

    counts = split.get("counts", {})
    expect = cfg["data"]["splits"]
    for name in ("train", "val", "test"):
        got, want = counts.get(name), expect.get(name)
        if want is not None and got != want:
            print(f"[warn] {name} 实际 {got} 张，配置写的 {want} 张（继续跑，但请核对）")
    return split


def build_datasets(cfg: dict):
    split = load_split(cfg)
    root = data_root(cfg)
    tr = ZodiacDataset(split["split"]["train"], root, build_transforms(cfg, True))
    va = ZodiacDataset(split["split"]["val"], root, build_transforms(cfg, False))
    te = ZodiacDataset(split["split"]["test"], root, build_transforms(cfg, False))
    return tr, va, te


# ---------------------------------------------------------------- DataLoader
def build_loaders(cfg: dict, augment: bool | None = None):
    """返回三个 DataLoader。augment=False 时训练集也不增强（消融 A2 用）。"""
    split = load_split(cfg)
    root = data_root(cfg)
    bs = int(cfg["train"]["batch_size"])
    nw = int(cfg["data"].get("num_workers", 4))
    seed = int(cfg.get("seed", 42))

    tr = ZodiacDataset(split["split"]["train"], root,
                       build_transforms(cfg, True, augment))
    va = ZodiacDataset(split["split"]["val"], root, build_transforms(cfg, False))
    te = ZodiacDataset(split["split"]["test"], root, build_transforms(cfg, False))

    # 训练集用固定 seed 的 generator：重跑顺序一致，实验可复现
    g = torch.Generator()
    g.manual_seed(seed)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=nw,
                              generator=g, pin_memory=pin)
    val_loader = DataLoader(va, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(te, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------- 自检
def _count_by_class(items, n_cls: int) -> list[int]:
    c = [0] * n_cls
    for it in items:
        c[int(it["label"])] += 1
    return c


def main() -> int:
    """python -m src.data —— 打印划分统计 + 一个 batch 的形状，不训练。"""
    from src.config import load_config, class_names_zh

    cfg = load_config()
    split = load_split(cfg)
    n_cls = int(cfg["train"]["num_classes"])
    zh = class_names_zh(cfg)

    print(f"split.json: {split_path(cfg)}  sha256={str(split.get('sha256'))[:12]}  "
          f"seed={split.get('seed')}")
    print(f"总数 {sum(split['counts'].values())} 张  {split['counts']}")
    print("\n类别     train  val  test")
    for i, name in enumerate(zh):
        row = [_count_by_class(split["split"][s], n_cls)[i]
               for s in ("train", "val", "test")]
        print(f"{name:<6}{row[0]:>6}{row[1]:>5}{row[2]:>6}")

    train_loader, val_loader, test_loader = build_loaders(cfg)
    print(f"\nbatch={cfg['train']['batch_size']}  "
          f"batch 数 train/val/test = {len(train_loader)}/{len(val_loader)}/{len(test_loader)}")

    x, y = next(iter(train_loader))
    print(f"一个 batch：x={tuple(x.shape)} {x.dtype}  y={tuple(y.shape)} "
          f"取值 [{y.min().item()}, {y.max().item()}]")
    print(f"归一化后范围：[{x.min():.2f}, {x.max():.2f}]（约 [-2.2, 2.7] 属正常）")

    x2, _ = next(iter(val_loader))
    print(f"验证集 batch：{tuple(x2.shape)}（不做增强）")
    print("\nOK：data.py 可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
