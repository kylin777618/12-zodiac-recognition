# -*- coding: utf-8 -*-
"""演示程序 —— 负责人：F（文献 · 演示 · 规范）。

用法（默认加载最终识别模型 ResNet50）：
    python -m src.app                                   # 最终识别模型 ResNet50
    python -m src.app --weight models/vgg16_best.pth    # 换模型现场对比
    python -m src.app --port 7861                       # 换端口（7860 被占用时）
    python -m src.app --host 127.0.0.1                  # 只给本机访问（本地答辩更安全）
    python -m src.app --share                           # 生成公网链接（需联网，现场别开）

要求（对齐答辩第 6 棒）：
1. 上传任意一张图片，输出 Top-1 类别（中文 + 拼音）与置信度，并列出 Top-3；
2. 权重从本地加载，断网可用；
3. 界面白底黑字，字号放大，投影到教室能看清。

实现说明：
- 模型结构一律走 ``src.models.build_model``，类别顺序与预处理一律读 ``configs/base.yaml``，
  本文件不硬编码类别名（只有显示用的拼音表 `PINYIN` 按类别顺序写死），
  保证和 C / D 训练时看到的输入完全一致；
- 权重里的 ``model`` / ``activation`` / ``classes`` 由训练脚本一起存下，加载时直接读，
  换权重不用改代码；权重缺失或对不上时给出明确报错，不静默降级成随机权重。
"""

from __future__ import annotations

import argparse
import os
import time

# 教室断网时 Gradio 会卡在版本检查 / 匿名统计上，必须在 import gradio 之前关掉
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from PIL import Image

from src.config import class_names, class_names_zh, load_config
from src.data import build_transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 拼音带声调：答辩时照着念不会念错，也方便助教核对中英文对应
PINYIN = ["shǔ", "niú", "hǔ", "tù", "lóng", "shé",
          "mǎ", "yáng", "hóu", "jī", "gǒu", "zhū"]

MODEL_NAMES = ("baseline_cnn", "vgg16", "resnet50")
MODEL_TITLES = {
    "baseline_cnn": "自建 4 层 CNN 基线",
    "vgg16": "VGG16 迁移学习",
    "resnet50": "ResNet50 迁移学习（最终识别模型）",
}

# 白底黑字 + 24pt 起跳：投影到教室后排也能看清（报告图 8 的界面就是这套样式）
CSS = """
:root {
    --body-text-size: 24pt;
    --block-title-text-size: 26pt;
    --block-label-text-size: 24pt;
    --button-large-text-size: 24pt;
}
body, .gradio-container {
    background: #ffffff !important;
    color: #111111 !important;
}
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }
.gradio-container h1 { font-size: 34pt !important; color: #111111 !important; letter-spacing: 2px; }
.gradio-container h2, .gradio-container h3 { font-size: 26pt !important; color: #111111 !important; }
.gradio-container .prose p, .gradio-container .prose li {
    font-size: 24pt !important; color: #111111 !important; line-height: 1.65 !important;
}
.gradio-container label, .gradio-container label span, .gradio-container .label-wrap span {
    font-size: 24pt !important; color: #111111 !important;
}
.gradio-container button { font-size: 24pt !important; }
.gradio-container .output-label, .gradio-container .label-container { font-size: 24pt !important; }
.footer-note p { font-size: 16pt !important; color: #555555 !important; }
footer { display: none !important; }
"""


# ------------------------------------------------------------------ 参数
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="12 生肖识别演示程序")
    p.add_argument("--weight", default="models/resnet50_best.pth",
                   help="本地权重路径，默认 models/resnet50_best.pth（最终识别模型）")
    p.add_argument("--model", default=None, choices=MODEL_NAMES,
                   help="模型名；不填则读权重里存的 model 字段，再退回文件名推断")
    p.add_argument("--port", type=int, default=7860)
    # 云平台（创空间 / 容器）里必须监听 0.0.0.0 才能被网关转发；本地演示可传 127.0.0.1
    p.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                   help="监听地址，默认 0.0.0.0（公网/容器可访问）")
    p.add_argument("--share", action="store_true",
                   help="生成公网链接（需要联网；现场演示不要加，断网会卡住）")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return p.parse_args(argv)


def resolve_weight_path(weight_path: str) -> str:
    """相对路径先按当前目录找，找不到再按仓库根目录找。"""
    if os.path.isabs(weight_path):
        return weight_path
    if os.path.isfile(weight_path):
        return os.path.abspath(weight_path)
    return os.path.join(REPO_ROOT, weight_path)


def guess_model_name(weight_path: str) -> str:
    stem = os.path.basename(weight_path).lower()
    for name in MODEL_NAMES:
        if name in stem:
            return name
    raise SystemExit(
        f"无法从权重文件名 '{os.path.basename(weight_path)}' 判断模型，"
        f"请用 --model 指定，可选：{', '.join(MODEL_NAMES)}"
    )


# ------------------------------------------------------------------ 加载权重
def load_checkpoint(weight_path: str):
    """读权重；先尝试带元信息的方式，失败再退回纯 state_dict。"""
    try:
        return torch.load(weight_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # 老权重可能是纯 state_dict 且含不支持的 pickle 对象
        raise SystemExit(f"读取权重失败：{weight_path}\n{exc}") from exc


def extract_state_dict(ckpt):
    """兼容几种常见保存方式：纯 state_dict / {"state_dict": ...} / {"model_state_dict": ...}。"""
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model_state", "net"):
            value = ckpt.get(key)
            if isinstance(value, dict):
                ckpt = value
                break
    return {k.removeprefix("module."): v for k, v in ckpt.items()}


def load_model(weight_path: str, model_name: str | None, device: torch.device):
    """按统一契约构建模型并加载本地权重，返回 (model, 说明文字, 权重元信息)。"""
    from src.models import build_model

    cfg = load_config()
    path = resolve_weight_path(weight_path)
    if not os.path.isfile(path):
        raise SystemExit(
            f"找不到权重文件：{path}\n"
            f"从 Release models-v1 下载后放到 models/（见 models/README.md）"
        )

    ckpt = load_checkpoint(path)
    meta = ckpt if isinstance(ckpt, dict) else {}
    name = model_name or meta.get("model") or guess_model_name(path)
    activation = meta.get("activation", "relu")

    model = build_model(name, num_classes=len(class_names(cfg)),
                        pretrained=False, activation=activation)
    try:
        model.load_state_dict(extract_state_dict(ckpt), strict=True)
    except RuntimeError as exc:
        raise SystemExit(
            f"权重与 {name} 的结构不匹配，请检查 --model 与权重文件是否配套：\n{exc}"
        ) from exc

    model.to(device).eval()
    note = f"{MODEL_TITLES.get(name, name)} ｜ 权重 {os.path.basename(path)}"
    return model, note, meta


# ------------------------------------------------------------------ 推理
def make_predict_fn(model, model_name: str, note: str, meta: dict, device: torch.device):
    cfg = load_config()
    names_en = class_names(cfg)
    names_zh = meta.get("classes_zh") or class_names_zh(cfg)
    if len(names_zh) != len(names_en):
        names_zh = class_names_zh(cfg)
    num_classes = len(names_en)
    tfm = build_transforms(cfg, train=False)   # 与验证/测试同一套预处理

    best_val = meta.get("best_val_accuracy")
    val_text = f"{best_val:.2%}" if isinstance(best_val, (int, float)) else "—"

    def predict(image):
        import gradio as gr

        if image is None:
            raise gr.Error("请先上传一张图片")
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")

        started = time.perf_counter()
        x = tfm(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0].float().cpu()
        cost_ms = (time.perf_counter() - started) * 1000

        top_p, top_i = probs.topk(min(3, num_classes))
        top_p, top_i = top_p.tolist(), top_i.tolist()

        # gr.Label 需要 {显示名: 置信度}，按置信度降序
        scores = {
            f"{names_zh[i]}（{PINYIN[i]}）" if i < len(PINYIN) else names_zh[i]: p
            for i, p in zip(top_i, top_p)
        }

        p1, i1 = top_p[0], top_i[0]
        top3 = " ｜ ".join(
            f"{names_zh[i]}（{PINYIN[i]}）{p:.2%}" if i < len(PINYIN)
            else f"{names_zh[i]} {p:.2%}"
            for i, p in zip(top_i, top_p)
        )
        if p1 < 0.5:
            hint = ("**置信度偏低**：这张图可能不属于这 12 类，或者主体太小、背景太杂。"
                    "现场演示建议换一张只有一只生肖、主体占画面一半以上的图片。")
        else:
            hint = "置信度较高，可以把 Top-1 直接作为这张图的识别结果。"

        detail = (
            f"## 识别结果：{names_zh[i1]}（{PINYIN[i1] if i1 < len(PINYIN) else names_en[i1]}）\n\n"
            f"**置信度：{p1:.2%}**\n\n"
            f"**Top-3**：{top3}\n\n"
            f"{hint}\n\n"
            f"---\n\n"
            f"{note} ｜ 验证集最优 {val_text} ｜ 设备 {device.type.upper()} ｜ 单张 {cost_ms:.0f} ms"
        )
        return scores, detail

    return predict


# ------------------------------------------------------------------ 界面
def build_theme():
    import gradio as gr

    return gr.themes.Base(
        primary_hue="blue",
        neutral_hue="gray",
    ).set(
        body_background_fill="#ffffff",
        block_background_fill="#ffffff",
        body_text_color="#111111",
        block_title_text_color="#111111",
        block_label_text_color="#333333",
    )


def build_ui(predict_fn, model_name: str):
    import gradio as gr

    with gr.Blocks(title="十二生肖识别", analytics_enabled=False) as demo:
        gr.Markdown(
            "# 十二生肖识别\n"
            "上传一张生肖图片，模型给出 **Top-1 类别、置信度与 Top-3 候选**。"
            f"当前加载：**{MODEL_TITLES.get(model_name, model_name)}**。"
        )
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(type="pil", label="上传图片", height=420,
                                 sources=["upload", "clipboard"])
                button = gr.Button("开始识别", variant="primary", size="lg")
            with gr.Column(scale=5):
                label = gr.Label(num_top_classes=3, label="Top-3 置信度", show_heading=False)
                detail = gr.Markdown("识别结果会显示在这里。")

        button.click(predict_fn, inputs=image, outputs=[label, detail])
        image.change(predict_fn, inputs=image, outputs=[label, detail])

        gr.Markdown(
            "权重全部从本地加载，**断网也能跑**；界面白底黑字、字号 ≥24pt，投影可读。",
            elem_classes=["footer-note"],
        )

    return demo


# ------------------------------------------------------------------ 入口
def main(argv=None) -> int:
    args = parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, note, meta = load_model(args.weight, args.model, device)
    model_name = meta.get("model") or args.model or guess_model_name(args.weight)
    predict_fn = make_predict_fn(model, model_name, note, meta, device)
    demo = build_ui(predict_fn, model_name)

    print(f"[信息] 模型：{model_name} ｜ {note} ｜ 设备 {device}")
    print(f"[信息] 监听 {args.host}:{args.port}；本机浏览器打开 http://127.0.0.1:{args.port}")
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        # 关掉服务端渲染：冷启动时前端编译会让 Gradio 的自检超时，
        # 容易误报 "localhost 不可访问"，关掉后秒开
        ssr_mode=False,
        theme=build_theme(),
        css=CSS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
