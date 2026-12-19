# -*- coding: utf-8 -*-
"""无需数据集，检查成员 C 的基线权重并打印当前指标。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import build_model  # noqa: E402


def main() -> int:
    weight_path = ROOT / "models" / "baseline_cnn_best.pth"
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    model = build_model("baseline_cnn", num_classes=12, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        output = model(torch.randn(1, 3, 224, 224))
    assert tuple(output.shape) == (1, 12)
    assert torch.isfinite(output).all()

    summaries = sorted((ROOT / "results/logs").glob("baseline_cnn_*_summary.json"))
    if not summaries:
        raise FileNotFoundError("缺少基线训练 summary")
    summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
    print(
        f"baseline_cnn: 权重加载及推理通过；"
        f"最佳验证 Acc={checkpoint['best_val_accuracy']:.2%}；"
        f"测试 Acc={summary['test_accuracy']:.2%}；"
        f"macro F1={summary['test_f1_macro']:.2%}；"
        f"最佳轮次={checkpoint['best_epoch']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
