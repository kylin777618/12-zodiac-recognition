# -*- coding: utf-8 -*-
"""生成图 4：自建 4 层 CNN 基线结构示意图（成员 C）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "fig4_baseline_arch.png"

BOXES = [
    ("Input\n3 × 224 × 224 RGB", "#e8eef7"),
    ("Conv1  3×3, 32 ch + BN + ReLU\nMaxPool 2×2  →  32 × 112 × 112", "#dce8f5"),
    ("Conv2  3×3, 64 ch + BN + ReLU\nMaxPool 2×2  →  64 × 56 × 56", "#dce8f5"),
    ("Conv3  3×3, 128 ch + BN + ReLU\nMaxPool 2×2  →  128 × 28 × 28", "#dce8f5"),
    ("Conv4  3×3, 256 ch + BN + ReLU\nMaxPool 2×2  →  256 × 14 × 14", "#dce8f5"),
    ("Global Average Pool  →  256 × 1 × 1", "#e3f0e3"),
    ("FC 256 + ReLU  (Dropout 0.5)", "#f4ead9"),
    ("FC 12  →  12 logits  (no Softmax)", "#f4dcdc"),
]


def main() -> int:
    fig, ax = plt.subplots(figsize=(7.2, 10.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("BaselineCNN: self-built 4-layer CNN baseline (0.46 M parameters)",
                 fontsize=12, pad=14)

    n = len(BOXES)
    top, bottom = 0.93, 0.045
    step = (top - bottom) / n
    box_h = step * 0.62
    for i, (text, color) in enumerate(BOXES):
        y = top - (i + 1) * step + (step - box_h) / 2
        box = FancyBboxPatch(
            (0.12, y), 0.76, box_h,
            boxstyle="round,pad=0.008,rounding_size=0.02",
            linewidth=1.1, edgecolor="#4a5568", facecolor=color,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(0.5, y + box_h / 2, text, ha="center", va="center",
                fontsize=9.5, transform=ax.transAxes)
        if i < n - 1:
            y_arrow_top = y
            y_arrow_bottom = top - (i + 2) * step + (step - box_h) / 2 + box_h
            ax.annotate(
                "", xy=(0.5, y_arrow_bottom + 0.002), xytext=(0.5, y_arrow_top - 0.002),
                arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=1.2),
                transform=ax.transAxes,
            )

    fig.text(
        0.5, 0.018,
        "ImageNet normalization · CrossEntropyLoss · Adam · cosine LR · early stopping (patience 5)",
        ha="center", va="center", fontsize=8.2, color="#4a5568",
    )
    fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
