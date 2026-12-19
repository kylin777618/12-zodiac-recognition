# -*- coding: utf-8 -*-
"""成员 D：VGG16 / ResNet50 的 12 组超参调参驱动。

用法：
    python -m src.tune --model all --epochs 12 --patience 3

冻结骨干时，分类头输入不随优化器、学习率和激活函数改变。因此先缓存一次
ImageNet 骨干特征，再训练 3×2×2 组分类头，结果与逐组重复骨干前向等价。
缓存阶段使用确定性的 Resize/CenterCrop（不启用随机增强）；正式最佳模型仍由
``src.train`` 使用训练增强并完成第二阶段解冻微调。每行都对应 JSONL 与权重。
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import itertools
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import abs_path, class_names, load_config
from src.data import build_loaders, load_split
from src.models import (build_model, classifier_head, count_parameters,
                        extract_backbone_features, freeze_backbone)
from src.train import build_optimizer, classification_metrics, set_seed

ROOT = Path(__file__).resolve().parent.parent
CSV_FIELDS = [
    "experiment_id", "model", "lr", "optimizer", "activation", "batch_size",
    "epochs_requested", "epochs_ran", "best_epoch", "train_accuracy",
    "val_accuracy", "val_loss", "test_accuracy", "precision_macro",
    "recall_macro", "f1_macro", "generalization_gap", "elapsed_seconds",
    "status", "log_file", "checkpoint",
]


def enumerate_trials(cfg: dict) -> list[dict]:
    """生成 12 组组合：3 学习率 × 2 优化器 × 2 激活函数。"""
    t = cfg["tuning"]
    trials = []
    for index, (lr, opt, act) in enumerate(itertools.product(
        t["learning_rates"], t["optimizers"], t["activations"]
    ), start=1):
        trials.append({
            "trial_id": index, "lr": float(lr), "optimizer": opt,
            "activation": act, "batch_size": int(t["batch_size"]),
            "epochs": int(t["epochs"]),
        })
    return trials


def _cache_path(cfg: dict, model_name: str) -> Path:
    path = Path(abs_path(cfg, "results")) / "features"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{model_name}_imagenet_features.pt"


@torch.inference_mode()
def _extract_split(model, loader, device, split_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    features, labels = [], []
    started = time.perf_counter()
    for index, (x, y) in enumerate(loader, start=1):
        feat = extract_backbone_features(model, x.to(device)).cpu()
        features.append(feat)
        labels.append(y.cpu())
        if index == 1 or index % 10 == 0 or index == len(loader):
            print(f"  {split_name}: {index}/{len(loader)} batches", flush=True)
    print(f"  {split_name}: {time.perf_counter() - started:.1f}s", flush=True)
    return torch.cat(features), torch.cat(labels)


def prepare_features(cfg: dict, model_name: str, force: bool = False) -> dict:
    """提取或复用 train/val/test 冻结特征，并记录数据划分指纹。"""
    path = _cache_path(cfg, model_name)
    split_sha = str(load_split(cfg).get("sha256"))
    if path.exists() and not force:
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        if bundle.get("split_sha256") == split_sha and bundle.get("model") == model_name:
            print(f"feature_cache={path}", flush=True)
            return bundle
        print("feature cache 与 split.json 不一致，重新提取", flush=True)

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # augment=False 只作用于训练集；val/test 本来就是确定性预处理。
    train_loader, val_loader, test_loader = build_loaders(cfg, augment=False)
    model = build_model(model_name, int(cfg["train"]["num_classes"]), pretrained=True)
    freeze_backbone(model, 5)
    model.to(device).eval()
    print(f"extract_features model={model_name} device={device} augment=False", flush=True)
    train_x, train_y = _extract_split(model, train_loader, device, "train")
    val_x, val_y = _extract_split(model, val_loader, device, "val")
    test_x, test_y = _extract_split(model, test_loader, device, "test")
    bundle = {
        "model": model_name, "split_sha256": split_sha,
        "weights": "torchvision ImageNet1K_V1 DEFAULT",
        "preprocessing": "Resize(256)+CenterCrop(224)+ImageNet Normalize; no augmentation",
        "feature_dim": int(train_x.shape[1]), "seed": int(cfg["seed"]),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train": (train_x, train_y), "val": (val_x, val_y), "test": (test_x, test_y),
    }
    torch.save(bundle, path)
    del model, train_loader, val_loader, test_loader
    gc.collect()
    print(f"saved_feature_cache={path} shape={tuple(train_x.shape)}", flush=True)
    return bundle


def _feature_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int,
                    shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size,
                      shuffle=shuffle, generator=generator)


def _head_epoch(head, loader, optimizer=None) -> tuple[dict, np.ndarray, np.ndarray]:
    training = optimizer is not None
    head.train(training)
    criterion = nn.CrossEntropyLoss()
    truth, pred = [], []
    loss_sum, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for x, y in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = head(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"出现非有限损失：{loss.item()}")
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
            truth.append(y.numpy())
            pred.append(logits.argmax(1).numpy())
    stats = {"loss": loss_sum / total, "accuracy": correct / total}
    return stats, np.concatenate(truth), np.concatenate(pred)


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _rewrite_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _append_row(path: Path, row: dict) -> None:
    rows = [old for old in _read_rows(path) if old["experiment_id"] != row["experiment_id"]]
    rows.append(row)
    rows.sort(key=lambda item: item["experiment_id"])
    _rewrite_csv(path, rows)


def run_trial(cfg: dict, model_name: str, trial: dict,
              feature_data: dict | None = None, record: bool = True) -> dict:
    """训练一组分类头，回填验证/测试 Acc、macro P/R/F1 与耗时。"""
    set_seed(int(cfg["seed"]))
    feature_data = feature_data or prepare_features(cfg, model_name)
    experiment_id = trial.get("experiment_id", f"{model_name}_T{int(trial['trial_id']):02d}")
    logs_dir = Path(abs_path(cfg, "logs"))
    trials_dir = Path(abs_path(cfg, "weights")) / "trials"
    logs_dir.mkdir(parents=True, exist_ok=True)
    trials_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{experiment_id}.jsonl"
    checkpoint_path = trials_dir / f"{experiment_id}.pth"
    started = time.perf_counter()

    # pretrained=False 只是不重复下载/初始化骨干；这里仅取分类头，骨干特征来自缓存。
    full_model = build_model(model_name, int(cfg["train"]["num_classes"]),
                             pretrained=False, activation=trial["activation"])
    head = classifier_head(full_model)
    train_loader = _feature_loader(*feature_data["train"], int(trial["batch_size"]),
                                   True, int(cfg["seed"]))
    val_loader = _feature_loader(*feature_data["val"], int(trial["batch_size"]), False,
                                 int(cfg["seed"]))
    test_loader = _feature_loader(*feature_data["test"], int(trial["batch_size"]), False,
                                  int(cfg["seed"]))
    optimizer = build_optimizer(trial["optimizer"], head.parameters(), float(trial["lr"]),
                                float(cfg["train"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(trial["epochs"]))
    )
    patience = int(trial.get("patience", cfg["train"]["early_stop_patience"]))
    best = {"val_accuracy": -1.0, "val_loss": math.inf, "epoch": 0}
    best_state, history, stale = None, [], 0
    status = "completed"
    try:
        for epoch in range(1, int(trial["epochs"]) + 1):
            epoch_lr = optimizer.param_groups[0]["lr"]
            train_stats, _, _ = _head_epoch(head, train_loader, optimizer)
            scheduler.step()
            val_stats, _, _ = _head_epoch(head, val_loader)
            row = {
                "experiment_id": experiment_id, "epoch": epoch,
                "train_loss": train_stats["loss"], "train_accuracy": train_stats["accuracy"],
                "val_loss": val_stats["loss"], "val_accuracy": val_stats["accuracy"],
                "lr": epoch_lr,
                "elapsed_seconds": time.perf_counter() - started,
            }
            history.append(row)
            print(
                f"{experiment_id} epoch {epoch:02d}/{trial['epochs']} "
                f"train_acc={row['train_accuracy']:.3%} val_acc={row['val_accuracy']:.3%}",
                flush=True,
            )
            improved = (row["val_accuracy"] > best["val_accuracy"] or
                        (row["val_accuracy"] == best["val_accuracy"] and row["val_loss"] < best["val_loss"]))
            if improved:
                best = {"epoch": epoch, "val_accuracy": row["val_accuracy"],
                        "val_loss": row["val_loss"], "train_accuracy": row["train_accuracy"]}
                best_state = copy.deepcopy(head.state_dict())
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
        if best_state is None:
            raise RuntimeError("没有产生有效检查点")
        head.load_state_dict(best_state)
        _, y_true, y_pred = _head_epoch(head, test_loader)
        metrics = classification_metrics(y_true, y_pred, int(cfg["train"]["num_classes"]))
        gap = best["train_accuracy"] - best["val_accuracy"]
        if gap >= 0.25:
            status = "overfit"
        result = {
            "experiment_id": experiment_id, "model": model_name,
            "lr": float(trial["lr"]), "optimizer": trial["optimizer"],
            "activation": trial["activation"], "batch_size": int(trial["batch_size"]),
            "epochs_requested": int(trial["epochs"]), "epochs_ran": len(history),
            "best_epoch": best["epoch"], "train_accuracy": best["train_accuracy"],
            "val_accuracy": best["val_accuracy"], "val_loss": best["val_loss"],
            "test_accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"], "f1_macro": metrics["f1_macro"],
            "generalization_gap": gap,
            "elapsed_seconds": time.perf_counter() - started, "status": status,
            "log_file": str(log_path.relative_to(ROOT)),
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        }
        torch.save({
            "format_version": 1, "model": model_name, "head_state_dict": best_state,
            "classes": class_names(cfg), "activation": trial["activation"],
            "feature_dim": feature_data["feature_dim"], "experiment_id": experiment_id,
            "trial": trial, "best": best, "test_metrics": metrics,
            "backbone": "torchvision ImageNet1K_V1 DEFAULT",
            "note": "分类头权重；正式推理需与同配置 ImageNet 骨干组合",
        }, checkpoint_path)
    except Exception as exc:
        status = "failed"
        result = {
            "experiment_id": experiment_id, "model": model_name,
            "lr": float(trial["lr"]), "optimizer": trial["optimizer"],
            "activation": trial["activation"], "batch_size": int(trial["batch_size"]),
            "epochs_requested": int(trial["epochs"]), "epochs_ran": len(history),
            "best_epoch": best["epoch"], "train_accuracy": best.get("train_accuracy", ""),
            "val_accuracy": best["val_accuracy"] if best["epoch"] else "",
            "val_loss": best["val_loss"] if best["epoch"] else "",
            "test_accuracy": "", "precision_macro": "", "recall_macro": "", "f1_macro": "",
            "generalization_gap": "", "elapsed_seconds": time.perf_counter() - started,
            "status": f"failed: {type(exc).__name__}: {exc}",
            "log_file": str(log_path.relative_to(ROOT)), "checkpoint": "",
        }
        log_path.write_text("", encoding="utf-8")
    with log_path.open("w", encoding="utf-8") as f:
        for item in history:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.write(json.dumps({"summary": result}, ensure_ascii=False) + "\n")
    if record:
        _append_row(Path(abs_path(cfg, "results")) / "调参记录.csv", result)
    print("trial_result=" + json.dumps(result, ensure_ascii=False), flush=True)
    del full_model, head, optimizer, scheduler, train_loader, val_loader, test_loader
    gc.collect()
    return result


def select_best(cfg: dict, model_name: str) -> dict | None:
    """只按验证集指标选最优，不用测试集参与模型选择。"""
    results_dir = Path(abs_path(cfg, "results"))
    rows = [r for r in _read_rows(results_dir / "调参记录.csv")
            if r["model"] == model_name and r["val_accuracy"]
            and not r["status"].startswith("failed")]
    if not rows:
        return None
    best = max(rows, key=lambda r: (float(r["val_accuracy"]), -float(r["val_loss"])))
    payload = {
        "model": model_name, "lr": float(best["lr"]), "optimizer": best["optimizer"],
        "activation": best["activation"], "batch_size": int(best["batch_size"]),
        "tuning_epochs": int(best["epochs_requested"]), "source_experiment": best["experiment_id"],
        "best_val_accuracy": float(best["val_accuracy"]),
        "test_accuracy_after_selection": float(best["test_accuracy"]),
        "selection_rule": "最高 val_accuracy；并列时最低 val_loss；测试集不参与选择",
        "head_checkpoint": best["checkpoint"],
        "finetune": {"freeze_epochs": "epochs//2", "unfreeze_stages": 2,
                     "freeze_stages": 3, "lr": float(best["lr"]) / 10.0},
        "completed_trials": len(rows), "expected_trials": 12,
        "selection_complete": len(rows) >= 12,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = results_dir / f"{model_name}_best_config.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def export_tables(cfg: dict) -> None:
    """从 CSV 自动生成表 3 与失败实验表，不手工填写数字。"""
    results_dir = Path(abs_path(cfg, "results"))
    rows = _read_rows(results_dir / "调参记录.csv")
    lines = [
        "# 表 3　VGG16 / ResNet50 超参数调参记录", "",
        "> 本表由 `src.tune` 从 `results/调参记录.csv` 自动生成；Acc/P/R/F1 均为小数，报告中可乘 100%。", "",
        "| 实验 | 模型 | 学习率 | 优化器 | 激活 | 实跑轮数 | 验证 Acc | 测试 Acc | macro P | macro R | macro F1 | 耗时(s) | 状态 |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        def fmt(key):
            return f"{float(r[key]):.4f}" if r[key] else "—"
        lines.append(
            f"| {r['experiment_id']} | {r['model']} | {float(r['lr']):g} | {r['optimizer']} | "
            f"{r['activation']} | {r['epochs_ran']}/{r['epochs_requested']} | {fmt('val_accuracy')} | "
            f"{fmt('test_accuracy')} | {fmt('precision_macro')} | {fmt('recall_macro')} | "
            f"{fmt('f1_macro')} | {float(r['elapsed_seconds']):.1f} | {r['status']} |"
        )
    (results_dir / "表3_调参记录.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    failed = [r for r in rows if r["status"] != "completed"]
    _rewrite_csv(results_dir / "失败实验.csv", failed) if failed else None


def _parse_ids(text: str) -> set[int]:
    ids = set()
    for part in text.split(","):
        if "-" in part:
            start, end = map(int, part.split("-", 1))
            ids.update(range(start, end + 1))
        elif part.strip():
            ids.add(int(part))
    if not ids or min(ids) < 1 or max(ids) > 12:
        raise ValueError("trial ids 必须在 1..12，例如 1-6 或 1,3,5")
    return ids


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="成员 D：两个迁移模型的 12 组调参")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--model", choices=["vgg16", "resnet50", "all"], default="all")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--trials", default="1-12", help="如 1-6、7-12 或 1,3,5")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--force", action="store_true", help="重跑已存在的实验并覆盖对应行")
    p.add_argument("--rebuild-features", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["data"]["num_workers"] = args.workers
    ids = _parse_ids(args.trials)
    models = ["vgg16", "resnet50"] if args.model == "all" else [args.model]
    existing = _read_rows(Path(abs_path(cfg, "results")) / "调参记录.csv")
    for model_name in models:
        features = prepare_features(cfg, model_name, force=args.rebuild_features)
        for trial in enumerate_trials(cfg):
            if trial["trial_id"] not in ids:
                continue
            trial["experiment_id"] = f"{model_name}_T{trial['trial_id']:02d}"
            if args.epochs:
                trial["epochs"] = args.epochs
            if args.batch_size:
                trial["batch_size"] = args.batch_size
            if args.patience is not None:
                trial["patience"] = args.patience
            if not args.force and any(r["experiment_id"] == trial["experiment_id"] for r in existing):
                print(f"skip existing {trial['experiment_id']}", flush=True)
                continue
            run_trial(cfg, model_name, trial, feature_data=features)
        best = select_best(cfg, model_name)
        if best:
            print("best_config=" + json.dumps(best, ensure_ascii=False), flush=True)
        del features
        gc.collect()
    export_tables(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
