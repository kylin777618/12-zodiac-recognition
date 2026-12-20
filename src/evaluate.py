# -*- coding: utf-8 -*-
"""评估与可视化 —— 负责人：E（评估与结果分析）。

对外契约（签名不要改，口径见 docs/统一技术口径.md 的“指标”一节）：
    compute_metrics(y_true, y_pred)            -> dict   # accuracy / precision_macro / recall_macro / f1_macro
    plot_confusion(y_true, y_pred, out_path)   -> None   # 12x12 混淆矩阵
    plot_curves(log_path, out_path)            -> None   # loss / acc 曲线，多模型叠画
    to_three_line_table(metrics_by_model)      -> str    # 报告用三线表（markdown）

要求：
    - 口径写死 macro，不用 weighted；
    - 测试集只评估一次（选模型只看验证集，最终评估才开测试集）；
    - 所有数字由本文件从 logs / 权重 / 测试集现算，不接受手改表格。

命令行（数据与权重就位后一键出全部图表与表格）：
    python -m src.evaluate                          # 三个模型各评估一次，导出图 5/6/7 与 results/模型对比.csv
    python -m src.evaluate --models resnet50        # 只评估最终识别模型
    python -m src.evaluate --export results/模型对比.csv

torch / matplotlib 等重依赖按需在函数内导入：纯指标函数（compute_metrics /
to_three_line_table）只依赖 numpy，便于脱离训练环境单测。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# 指标列顺序（三线表与 CSV 共用），数字口径写死 macro
METRIC_KEYS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision_macro": "macro P",
    "recall_macro": "macro R",
    "f1_macro": "macro F1",
}

# 图 5 / 6 / 7 的默认输出（与报告大纲的编号一致）
FIG5 = ROOT / "results" / "fig5_curves.png"
FIG6 = ROOT / "results" / "fig6_confusion.png"
FIG7 = ROOT / "results" / "fig7_errors.png"
MODEL_COMPARE_CSV = ROOT / "results" / "模型对比.csv"


# ------------------------------------------------------------------ 指标
def _confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _infer_num_classes(y_true, y_pred, num_classes: int | None) -> int:
    if num_classes is None:
        num_classes = int(max(int(np.max(y_true)), int(np.max(y_pred)))) + 1
    if num_classes < 1:
        raise ValueError("num_classes 必须 >= 1")
    return int(num_classes)


def compute_metrics(y_true, y_pred, num_classes: int | None = None) -> dict:
    """计算 Accuracy 与 macro Precision / Recall / F1。

    与 src/train.py 的 ``classification_metrics`` 完全同口径：直接由混淆矩阵
    计算，空预测类的 P/R 按 0 处理，再对 num_classes 类取平均（macro）。
    测试集每个类都有样本，因此 y_true 覆盖全部类别，num_classes 默认由标签自动推断。
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 与 y_pred 形状不一致：{y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("y_true 为空，无法计算指标")
    num_classes = _infer_num_classes(y_true, y_pred, num_classes)

    cm = _confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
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


def per_class_metrics(y_true, y_pred, num_classes: int | None = None) -> dict:
    """返回每类的 precision / recall / f1 / support 与混淆矩阵（供三线表与图 6）。"""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    num_classes = _infer_num_classes(y_true, y_pred, num_classes)
    cm = _confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator,
                   out=np.zeros_like(tp), where=denominator > 0)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": actual.astype(np.int64).tolist(),
        "confusion": cm.tolist(),
    }


# ------------------------------------------------------------------ 三线表
def to_three_line_table(metrics_by_model: dict) -> str:
    """把多模型指标渲染成报告用 markdown 三线表（数值输出为百分数，两位小数）。

    metrics_by_model 形如：:

        {"resnet50": {"accuracy": 0.9133, "precision_macro": 0.9171, ...}, ...}

    行按传入顺序输出；缺少的键记 “—”。示例：:

        | 模型 | Accuracy | macro P | macro R | macro F1 |
        | --- | ---: | ---: | ---: | ---: |
        | resnet50 | 91.33% | 91.71% | 91.33% | 91.35% |
    """
    header = ["模型"] + [METRIC_LABELS[k] for k in METRIC_KEYS]
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] + ["---:"] * len(METRIC_KEYS)) + " |"]
    for model, metrics in metrics_by_model.items():
        cells = [str(model)]
        for key in METRIC_KEYS:
            value = metrics.get(key)
            cells.append(f"{value:.2%}" if isinstance(value, (int, float)) else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def to_per_class_table(y_true, y_pred, classes_zh, num_classes: int | None = None) -> str:
    """每类 P/R/F1 三线表（markdown），供报告“五.3”引用。"""
    pc = per_class_metrics(y_true, y_pred, num_classes)
    header = ["类别", "样本数", "Precision", "Recall", "F1"]
    lines = ["| " + " | ".join(header) + " |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for i, name in enumerate(classes_zh):
        lines.append(
            f"| {name} | {pc['support'][i]} | {pc['precision'][i]:.2%} "
            f"| {pc['recall'][i]:.2%} | {pc['f1'][i]:.2%} |"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ 字体
def _configure_cjk_font() -> str | None:
    """尽力启用中文字体；返回命中的字体名，找不到返回 None（调用方退回英文标签）。"""
    import matplotlib
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                  "PingFang SC", "Source Han Sans SC", "WenQuanYi Micro Hei"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return None


def _class_labels(classes_zh=None, classes=None, num_classes: int = 12) -> list[str]:
    """按「中文 > 拼音 > 数字」的优先级返回类别标签；中文仅在字体可用时使用。"""
    if classes_zh is not None and len(classes_zh) >= num_classes:
        if _configure_cjk_font() is not None:
            return [str(classes_zh[i]) for i in range(num_classes)]
    if classes is not None and len(classes) >= num_classes:
        return [str(classes[i]) for i in range(num_classes)]
    return [str(i) for i in range(num_classes)]


# ------------------------------------------------------------------ 混淆矩阵
def plot_confusion(y_true, y_pred, out_path: str, classes_zh=None, classes=None,
                   num_classes: int | None = None, title: str | None = None) -> None:
    """画 12×12 混淆矩阵并保存 PNG（报告图 6）。

    可选传 classes_zh（中文）与 classes（拼音目录名）；有中文字体时用中文，
    否则退回拼音。矩阵按行归一化，格内同时标注样本数与百分比。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    num_classes = _infer_num_classes(y_true, y_pred, num_classes)
    cm = _confusion_matrix(y_true, y_pred, num_classes)
    labels = _class_labels(classes_zh, classes, num_classes)

    # 行归一化便于看“每类被分到哪”，避免样本量不同掩盖分布
    row_sums = cm.sum(axis=1, keepdims=True, dtype=np.float64)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64),
                     where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(num_classes), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(num_classes), labels=labels)
    ax.set_xlabel("预测类别 (Predicted)", fontsize=11)
    ax.set_ylabel("真实类别 (True)", fontsize=11)
    ax.set_title(title or "12 生肖分类混淆矩阵（按行归一化）", fontsize=12, pad=12)

    threshold = 0.5
    for i in range(num_classes):
        for j in range(num_classes):
            n = int(cm[i, j])
            pct = norm[i, j]
            color = "white" if pct > threshold else "black"
            ax.text(j, i, f"{n}\n{pct:.0%}", ha="center", va="center",
                    fontsize=7.5, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("占比", fontsize=10)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


# ------------------------------------------------------------------ 训练曲线
def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _model_from_path(path: str) -> str:
    stem = Path(path).stem
    for name in ("baseline_cnn", "resnet50", "vgg16"):
        if name in stem:
            return name
    return stem


def _resolve_log_paths(log_path) -> list[str]:
    """log_path 支持：单个文件、目录（收集 *.jsonl）、或路径列表。"""
    if isinstance(log_path, (list, tuple)):
        paths = []
        for p in log_path:
            paths.extend(_resolve_log_paths(p))
        return paths
    p = Path(log_path)
    if p.is_dir():
        return [str(x) for x in sorted(p.glob("*.jsonl"))]
    if p.is_file():
        return [str(p)]
    raise FileNotFoundError(f"找不到训练日志：{log_path}")


def plot_curves(log_path, out_path: str) -> None:
    """读训练 JSONL 日志画 loss / acc 曲线，支持多模型叠画（报告图 5）。

    log_path 可传单个 .jsonl、包含若干 .jsonl 的目录、或 .jsonl 路径列表。
    每个文件画 train（虚线）与 val（实线）两条线；同一模型共享颜色。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_cjk_font()

    paths = _resolve_log_paths(log_path)
    if not paths:
        raise FileNotFoundError(f"没有可画的日志：{log_path}")

    colors = plt.cm.tab10(np.linspace(0, 1, max(3, len(paths))))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    for idx, path in enumerate(paths):
        name = _model_from_path(path)
        color = colors[idx % len(colors)]
        rows = _read_jsonl(path)
        epochs = [int(r["epoch"]) for r in rows]
        axes[0].plot(epochs, [r["train_loss"] for r in rows], "--",
                     color=color, lw=1.4, label=f"{name} train", alpha=0.85)
        axes[0].plot(epochs, [r["val_loss"] for r in rows], "-",
                     color=color, lw=1.8, label=f"{name} val")
        axes[1].plot(epochs, [r["train_accuracy"] for r in rows], "--",
                     color=color, lw=1.4, label=f"{name} train", alpha=0.85)
        axes[1].plot(epochs, [r["val_accuracy"] for r in rows], "-",
                     color=color, lw=1.8, label=f"{name} val")

    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross entropy")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=1)
    fig.suptitle("三模型训练曲线（虚线=train，实线=val）", fontsize=12)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


# ------------------------------------------------------------------ 错误案例
def plot_errors(samples, out_path: str, classes_zh=None, classes=None) -> None:
    """画错误案例网格（报告图 7）。samples 为可迭代，每项含 image / true / pred / prob。

    image 可为 PIL.Image 或图片路径；true/pred 为类别 id；prob 为该预测的置信度。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    _configure_cjk_font()

    samples = list(samples)
    if not samples:
        raise ValueError("没有错误案例可画（测试集全对）")

    num_classes = max(s["pred"] for s in samples) + 1
    labels = _class_labels(classes_zh, classes, num_classes)

    ncols = min(3, len(samples))
    nrows = (len(samples) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.4 * nrows),
                             squeeze=False)
    for idx, s in enumerate(samples):
        ax = axes[idx // ncols][idx % ncols]
        img = s["image"]
        if isinstance(img, (str, os.PathLike)):
            img = Image.open(img).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"真实 {labels[s['true']]}\n预测 {labels[s['pred']]} "
                     f"({s['prob']:.0%})", fontsize=10)
        ax.axis("off")
    for idx in range(len(samples), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle("错误案例（真实 / 预测 / 置信度）", fontsize=13)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


# ------------------------------------------------------------------ 测试集预测
def _predict_test(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """跑一遍测试集，返回 (y_true, y_pred, prob_top1, avg_loss)。"""
    import torch
    from torch import nn

    model.eval()
    criterion = nn.CrossEntropyLoss()
    truths, preds, probs = [], [], []
    loss_sum, count = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += criterion(logits, y).item() * y.size(0)
            count += y.size(0)
            truths.append(y.cpu().numpy())
            preds.append(logits.argmax(dim=1).cpu().numpy())
            probs.append(torch.softmax(logits, dim=1).max(dim=1).values.cpu().numpy())
    return (np.concatenate(truths), np.concatenate(preds),
            np.concatenate(probs), loss_sum / max(count, 1))


def _load_model(model_name: str, weight_path: str, num_classes: int, device):
    import torch

    from src.models import build_model

    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    model = build_model(model_name, num_classes=num_classes, pretrained=False,
                        activation=ckpt.get("activation", "relu"))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def _final_log(logs_dir: Path, model_name: str) -> Path:
    """从该模型的 *_summary.json 里读出最终训练日志路径（可追溯到 summary）。"""
    summaries = sorted(logs_dir.glob(f"{model_name}_*_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"缺少 {model_name} 的最终训练 summary：{logs_dir}")
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    log_rel = summary.get("log")
    if not log_rel:
        raise FileNotFoundError(f"{summaries[-1]} 里没有 log 字段")
    log_path = Path(log_rel)
    if not log_path.is_absolute():
        log_path = ROOT / log_path
    return log_path


# ------------------------------------------------------------------ 主流程
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="12 生肖识别评估与可视化（成员 E）")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--models", nargs="+", default=None,
                   choices=["baseline_cnn", "vgg16", "resnet50"],
                   help="默认评估全部三个模型")
    p.add_argument("--weight", default="",
                   help="只评估单个模型时可显式指定权重；多模型时从 models/{model}_best.pth 读取")
    p.add_argument("--device", default=None, help="默认 cuda（可用时），否则 cpu")
    p.add_argument("--export", default=str(MODEL_COMPARE_CSV))
    p.add_argument("--fig5", default=str(FIG5))
    p.add_argument("--fig6", default=str(FIG6))
    p.add_argument("--fig7", default=str(FIG7))
    p.add_argument("--per-class", default=str(ROOT / "results" / "每类指标三线表.md"))
    p.add_argument("--top-errors", type=int, default=3, help="图 7 展示的错误案例数")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    import torch

    from src.config import class_names, class_names_zh, load_config
    from src.data import build_datasets
    from src.data import ZodiacDataset

    cfg = load_config(args.config)
    classes = class_names(cfg)
    classes_zh = class_names_zh(cfg)
    num_classes = int(cfg["train"]["num_classes"])

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models_to_eval = args.models or list(cfg["models"])
    if args.weight and len(models_to_eval) != 1:
        raise ValueError("--weight 只在评估单个模型时使用")

    # 只构建测试集（不碰训练/验证，避免任何测试集泄漏的嫌疑）
    test_ds = build_datasets(cfg)[2]
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_ds, batch_size=int(cfg["train"]["batch_size"]),
                             shuffle=False, num_workers=int(cfg["data"].get("num_workers", 4)))

    results_dir = ROOT / "results"
    logs_dir = ROOT / "results" / "logs"
    weights_dir = ROOT / "models"

    rows = []
    best = {"model": None, "f1": -1.0, "y_true": None, "y_pred": None}
    print(f"device={device}  测试集 {len(test_ds)} 张，模型 {models_to_eval}", flush=True)

    for model_name in models_to_eval:
        weight_path = args.weight or str(weights_dir / f"{model_name}_best.pth")
        if not Path(weight_path).exists():
            raise FileNotFoundError(
                f"找不到权重：{weight_path}\n"
                f"从 Release models-v1 下载后放入 models/（见 models/README.md）"
            )
        model, ckpt = _load_model(model_name, weight_path, num_classes, device)
        y_true, y_pred, y_prob, test_loss = _predict_test(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred, num_classes)

        # 图 6 素材：每个模型都存一张 confusion_{model}.png，另存最优模型为 fig6
        plot_confusion(y_true, y_pred, str(results_dir / f"confusion_{model_name}.png"),
                       classes_zh=classes_zh, classes=classes, num_classes=num_classes,
                       title=f"混淆矩阵 · {model_name}（测试 Acc {metrics['accuracy']:.2%}）")

        rows.append({
            "model": model_name,
            "best_val_accuracy": ckpt.get("best_val_accuracy"),
            "best_epoch": ckpt.get("best_epoch"),
            "test_accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "test_loss": test_loss,
            "test_samples": int(len(y_true)),
            "weight": str(Path(weight_path).relative_to(ROOT)) if Path(weight_path).is_absolute()
                      else weight_path,
        })
        print(f"{model_name}: acc={metrics['accuracy']:.2%}  "
              f"macro P/R/F1={metrics['precision_macro']:.2%}/"
              f"{metrics['recall_macro']:.2%}/{metrics['f1_macro']:.2%}", flush=True)

        if metrics["f1_macro"] > best["f1"]:
            best = {"model": model_name, "f1": metrics["f1_macro"],
                    "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}

    # 导出 模型对比.csv（列顺序见 METRIC_KEYS，值保留完整精度，报告按需格式化）
    fieldnames = ["model", "best_val_accuracy", "best_epoch", "test_accuracy",
                  "precision_macro", "recall_macro", "f1_macro", "test_loss",
                  "test_samples", "weight"]
    export_path = Path(args.export)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    with export_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{row[k]:.6f}" if isinstance(row[k], float) else row[k])
                             for k in fieldnames})

    print("\n" + to_three_line_table({r["model"]: {
        "accuracy": r["test_accuracy"], "precision_macro": r["precision_macro"],
        "recall_macro": r["recall_macro"], "f1_macro": r["f1_macro"],
    } for r in rows}))

    # 图 5：三模型训练曲线（用各模型的最终日志，追溯到 summary 的 log 字段）
    log_paths = [_final_log(logs_dir, m) for m in models_to_eval]
    plot_curves(log_paths, args.fig5)

    # 图 6：最优模型的混淆矩阵另存为 fig6
    best_metrics = compute_metrics(best["y_true"], best["y_pred"], num_classes)
    plot_confusion(best["y_true"], best["y_pred"], args.fig6,
                   classes_zh=classes_zh, classes=classes, num_classes=num_classes,
                   title=f"混淆矩阵 · 最优模型 {best['model']}（测试 Acc {best_metrics['accuracy']:.2%}）")

    # 图 7：错误案例（取预测置信度最高的若干错分样本，更“有把握还错”）
    wrong = np.where(best["y_true"] != best["y_pred"])[0]
    if len(wrong):
        order = wrong[np.argsort(-best["y_prob"][wrong])][: args.top_errors]
        error_samples = []
        for i in order:
            error_samples.append({
                "image": str(Path(cfg["data"]["root"]) / test_ds.items[int(i)]["path"]),
                "true": int(best["y_true"][i]),
                "pred": int(best["y_pred"][i]),
                "prob": float(best["y_prob"][i]),
            })
        plot_errors(error_samples, args.fig7, classes_zh=classes_zh, classes=classes)
    else:
        print("测试集无错分样本，跳过图 7")

    # 每类 P/R/F1 三线表
    per_class_path = Path(args.per_class)
    per_class_path.parent.mkdir(parents=True, exist_ok=True)
    per_class_path.write_text(
        f"# 每类 P/R/F1 三线表（最优模型 {best['model']}）\n\n"
        + to_per_class_table(best["y_true"], best["y_pred"], classes_zh, num_classes)
        + "\n", encoding="utf-8")
    print(f"saved {per_class_path}")
    print(f"saved {export_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
