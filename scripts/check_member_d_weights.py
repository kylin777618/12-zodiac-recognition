# -*- coding: utf-8 -*-
"""无需数据集，检查成员 D 两个最终权重并打印当前正式测试指标。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import build_model  # noqa: E402


def main() -> int:
    for model_name in ("vgg16", "resnet50"):
        weight_path = ROOT / "models" / f"{model_name}_best.pth"
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
        model = build_model(model_name, num_classes=12, pretrained=False,
                            activation=checkpoint["activation"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        with torch.inference_mode():
            output = model(torch.randn(1, 3, 224, 224))
        assert tuple(output.shape) == (1, 12)
        assert torch.isfinite(output).all()

        summaries = sorted((ROOT / "results/logs").glob(
            f"{model_name}_member_d_*_summary.json"
        ))
        if not summaries:
            raise FileNotFoundError(f"缺少 {model_name} 最终指标 summary")
        summary = json.loads(summaries[-1].read_text(encoding="utf-8"))
        print(
            f"{model_name}: 权重加载及推理通过；"
            f"验证 Acc={checkpoint['best_val_accuracy']:.2%}；"
            f"测试 Acc={summary['test_accuracy']:.2%}；"
            f"macro F1={summary['test_f1_macro']:.2%}；"
            f"最佳阶段={checkpoint['stage']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
