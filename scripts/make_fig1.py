# -*- coding: utf-8 -*-
"""生成图 1：12 生肖识别技术路线图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "fig1_technical_route.png"

STAGES = [
    ("数据层", "3000 张（12 类 × 250）\n清洗去重\n8:1:1 分层划分\nsplit.json 锁定", "#e8eef7"),
    ("预处理 + 三模型", "224×224\nImageNet 归一化\n训练集随机增强\nBaselineCNN\nVGG16 / ResNet50", "#dce8f5"),
    ("训练、调参与评估", "交叉熵 · Adam/SGD\ncosine · 早停\n12 组超参网格\nAcc / macro P/R/F1\n混淆矩阵 · A1–A4 消融", "#e3f0e3"),
    ("部署与演示", "最终识别：ResNet50\nGradio 演示\nTop-1 / Top-3 + 置信度\n本地权重，断网可跑", "#f4dcdc"),
]


def _use_cjk_font() -> None:
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def main() -> int:
    _use_cjk_font()
    fig, ax = plt.subplots(figsize=(10.4, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("12 生肖识别技术路线", fontsize=16, pad=14, fontweight="bold")

    n = len(STAGES)
    gap = 0.035
    width = (1 - gap * (n + 1)) / n
    y, height = 0.16, 0.68
    for i, (title, body, color) in enumerate(STAGES):
        x = gap + i * (width + gap)
        box = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.1, edgecolor="#4a5568", facecolor=color,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height - 0.085, title,
                ha="center", va="center", fontsize=13, fontweight="bold",
                transform=ax.transAxes)
        ax.text(x + width / 2, y + height * 0.42, body,
                ha="center", va="center", fontsize=9.6, linespacing=1.65,
                transform=ax.transAxes)
        if i < n - 1:
            x1 = x + width + gap * 0.12
            x2 = x + width + gap * 0.88
            ax.annotate(
                "", xy=(x2, y + height / 2), xytext=(x1, y + height / 2),
                arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=1.5),
                transform=ax.transAxes,
            )

    fig.text(0.5, 0.055,
             "输入任意生肖图片 → 同一份数据划分、同一套指标口径 → 最终识别与 Gradio 演示",
             ha="center", va="center", fontsize=9.5, color="#4a5568")
    fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
