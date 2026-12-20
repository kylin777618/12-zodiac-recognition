# -*- coding: utf-8 -*-
"""统一训练入口 —— C 的基线训练与 D 的两段式迁移训练。

示例：
    python -m src.train --model vgg16 --finetune --epochs 10 --freeze-epochs 5
    python -m src.train --model resnet50 --finetune --epochs 10 --freeze-epochs 5

每轮写 JSONL 日志并保存 last checkpoint；按验证准确率保存 ``*_best.pth``。
测试集只在训练结束、恢复最佳权重后评估一次。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.config import abs_path, class_names, class_names_zh, load_config
from src.data import build_loaders
from src.models import build_model, count_parameters, freeze_backbone

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """固定 Python、NumPy、PyTorch 随机性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(name: str, params, lr: float, weight_decay: float):
    """按调参口径创建 SGD 或 Adam。"""
    key = name.lower()
    if key == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True,
                               weight_decay=weight_decay)
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"不支持的优化器：{name}；可选 sgd / adam")


@torch.inference_mode()
def predict_loader(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """返回真实标签、预测标签和平均交叉熵。"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    truth, predictions = [], []
    loss_sum, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * y.size(0)
        count += y.size(0)
        truth.append(y.cpu().numpy())
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(truth), np.concatenate(predictions), loss_sum / max(count, 1)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 12) -> dict:
    """计算 Accuracy 与 macro P/R/F1，空预测类的指标按 0 处理。

    直接由混淆矩阵计算，避免为了四个指标额外依赖 scikit-learn。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    tp = np.diag(confusion).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    actual = confusion.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator,
                   out=np.zeros_like(tp), where=denominator > 0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
    }


def _run_epoch(model, loader, device, optimizer=None) -> dict:
    """训练一轮（optimizer 非空）或评估一轮。"""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return {"loss": loss_sum / total, "accuracy": correct / total}


def _checkpoint_payload(model, history, best, epoch, args, cfg, stage) -> dict:
    total, trainable = count_parameters(model)
    return {
        "format_version": 1,
        "model": args.model,
        "state_dict": model.state_dict(),
        "classes": class_names(cfg),
        "classes_zh": class_names_zh(cfg),
        "input_size": int(cfg["data"]["img_size"]),
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_classes": int(cfg["train"]["num_classes"]),
        "activation": args.activation,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "batch_size": int(cfg["train"]["batch_size"]),
        "seed": int(cfg["seed"]),
        "stage": stage,
        "freeze_stages": 5 if stage == "head" else (3 if stage == "finetune" else 0),
        "epoch": epoch,
        "best_epoch": best["epoch"],
        "best_val_accuracy": best["val_accuracy"],
        "params_total": total,
        "params_trainable": trainable,
        "history": history,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def _save_curve(history: list[dict], path: Path) -> None:
    """保存英文标注训练曲线，避免不同系统缺中文字体。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.lineplot(data=df, x="epoch", y="train_loss", label="train", ax=axes[0])
    sns.lineplot(data=df, x="epoch", y="val_loss", label="val", ax=axes[0])
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross entropy")
    sns.lineplot(data=df, x="epoch", y="train_accuracy", label="train", ax=axes[1])
    sns.lineplot(data=df, x="epoch", y="val_accuracy", label="val", ax=axes[1])
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def fit(args, cfg: dict) -> dict:
    """执行完整训练，供命令行调用；所有产物均来自本次真实计算。"""
    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = Path(abs_path(cfg, "weights"))
    logs_dir = Path(abs_path(cfg, "logs"))
    results_dir = Path(abs_path(cfg, "results"))
    for directory in (weights_dir, logs_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    stem = f"{args.model}{suffix}_{stamp}"
    if args.resume:
        candidates = sorted(weights_dir.glob(f"{args.model}{suffix}_last.pth"))
        if not candidates:
            raise FileNotFoundError(f"找不到可恢复检查点：{candidates}")
        last_path = candidates[0]
        log_candidates = sorted(logs_dir.glob(f"{args.model}{suffix}_*.jsonl"))
        if not log_candidates:
            raise FileNotFoundError("找不到与 last checkpoint 对应的 JSONL 日志")
        log_path = log_candidates[0]
        curve_path = results_dir / f"{args.model}_curve.png"
    else:
        last_path = weights_dir / f"{args.model}{suffix}_last.pth"
        log_path = logs_dir / f"{stem}.jsonl"
        curve_path = results_dir / f"{args.model}_curve.png"

    train_loader, val_loader, test_loader = build_loaders(
        cfg, augment=False if getattr(args, "no_augment", False) else None)
    model = build_model(args.model, int(cfg["train"]["num_classes"]),
                        pretrained=not args.no_pretrained, activation=args.activation)
    model.to(device)
    total_params, _ = count_parameters(model)
    print(f"device={device}  model={args.model}  params(M)={total_params / 1e6:.2f}", flush=True)

    history, best, start_epoch = [], {"epoch": 0, "val_accuracy": -1.0, "val_loss": float("inf")}, 1
    optimizer = scheduler = None
    current_stage = None
    resumed_stage = None
    if args.resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        history = ckpt["history"]
        best = ckpt["best"]
        start_epoch = ckpt["epoch"] + 1
        resumed_stage = ckpt["stage"]
        print(f"resume={last_path}  start_epoch={start_epoch}", flush=True)
    elif args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        if "head_state_dict" in init:
            from src.models import classifier_head
            classifier_head(model).load_state_dict(init["head_state_dict"])
        else:
            model.load_state_dict(init["state_dict"])
        print(f"initialized_from={args.init}", flush=True)

    patience = int(cfg["train"]["early_stop_patience"])
    stale_epochs = 0
    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        if args.model == "baseline_cnn" and not args.finetune:
            stage = "full"
        else:
            stage = "head" if epoch <= args.freeze_epochs else ("finetune" if args.finetune else "head")
        if stage != current_stage:
            if stage == "head":
                freeze_backbone(model, 5 if args.model != "baseline_cnn" else 4)
                stage_lr = args.lr
                stage_epochs = args.freeze_epochs
            elif stage == "finetune":
                freeze_backbone(model, 3)
                stage_lr = args.lr / 10.0
                stage_epochs = args.epochs - args.freeze_epochs
            else:
                freeze_backbone(model, 0)
                stage_lr = args.lr
                stage_epochs = args.epochs
            optimizer = build_optimizer(args.optimizer,
                                        (p for p in model.parameters() if p.requires_grad),
                                        stage_lr, float(cfg["train"]["weight_decay"]))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, stage_epochs)
            )
            if args.resume and resumed_stage == stage and epoch == start_epoch:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            current_stage = stage
            print(f"stage={stage}  lr={stage_lr:g}", flush=True)

        epoch_started = time.perf_counter()
        train_stats = _run_epoch(model, train_loader, device, optimizer)
        scheduler.step()
        val_stats = _run_epoch(model, val_loader, device)
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            # 记录本轮实际使用的学习率，而非 scheduler.step() 后的下一轮学习率。
            "lr": stage_lr,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}/{args.epochs} [{stage}] "
            f"train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.3%} "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.3%} "
            f"time={row['epoch_seconds']:.1f}s", flush=True,
        )

        improved = (row["val_accuracy"] > best["val_accuracy"] or
                    (row["val_accuracy"] == best["val_accuracy"] and row["val_loss"] < best["val_loss"]))
        if improved:
            best = {"epoch": epoch, "val_accuracy": row["val_accuracy"], "val_loss": row["val_loss"]}
            payload = _checkpoint_payload(model, history, best, epoch, args, cfg, stage)
            torch.save(payload, weights_dir / f"{args.model}_best.pth")
            stale_epochs = 0
        else:
            stale_epochs += 1

        with log_path.open("w", encoding="utf-8") as f:
            for item in history:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history, "best": best, "epoch": epoch, "stage": stage,
        }, last_path)
        _save_curve(history, curve_path)
        if stale_epochs >= patience:
            print(f"early_stop: {patience} 轮验证集无提升", flush=True)
            break

    best_path = weights_dir / f"{args.model}_best.pth"
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    y_true, y_pred, test_loss = predict_loader(model, test_loader, device)
    metrics = classification_metrics(y_true, y_pred, int(cfg["train"]["num_classes"]))
    summary = {
        "model": args.model, "best_epoch": best_ckpt["best_epoch"],
        "best_val_accuracy": best_ckpt["best_val_accuracy"], "test_loss": test_loss,
        **{f"test_{key}": value for key, value in metrics.items()},
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device), "log": str(log_path.relative_to(ROOT)),
        "weights": str(best_path.relative_to(ROOT)),
    }
    summary_path = log_path.with_name(log_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("final=" + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="12 生肖识别训练脚本")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--model", choices=["baseline_cnn", "vgg16", "resnet50"], default="baseline_cnn")
    p.add_argument("--finetune", action="store_true", help="第二阶段解冻骨干后两个阶段，lr 降为 1/10")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--freeze-epochs", type=int, default=None, help="第一阶段只训分类头的轮数")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--optimizer", choices=["sgd", "adam"], default=None)
    p.add_argument("--activation", choices=["relu", "leaky_relu"], default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--tag", default="", help="实验编号，写进日志文件名")
    p.add_argument("--init", default="", help="从完整权重或调参分类头 checkpoint 初始化")
    p.add_argument("--resume", action="store_true", help="从 models/{model}_{tag}_last.pth 续训")
    p.add_argument("--no-pretrained", action="store_true", help="仅调试用；正式迁移实验不要使用")
    p.add_argument("--no-augment", action="store_true", help="关掉训练集数据增强（E 消融 A2「去增强」用）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    args.epochs = args.epochs or int(cfg["train"]["epochs"])
    args.lr = args.lr or float(cfg["train"]["lr"])
    args.optimizer = args.optimizer or str(cfg["train"]["optimizer"])
    args.activation = args.activation or "relu"
    args.freeze_epochs = (args.freeze_epochs if args.freeze_epochs is not None
                          else (max(1, args.epochs // 2) if args.finetune else args.epochs))
    if args.epochs < 1 or not 0 <= args.freeze_epochs <= args.epochs:
        raise ValueError("epochs 必须 >=1，freeze_epochs 必须在 0..epochs 之间")
    if args.finetune and args.freeze_epochs == args.epochs:
        raise ValueError("--finetune 需要至少保留一轮解冻微调")
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.workers is not None:
        cfg["data"]["num_workers"] = args.workers
    fit(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
