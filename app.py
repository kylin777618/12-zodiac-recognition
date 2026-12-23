# -*- coding: utf-8 -*-
"""云平台入口（ModelScope 创空间 / Hugging Face Space 默认执行根目录的 app.py）。

本文件只做一件事：把仓库根目录放进 sys.path，再把启动交给 src.app.main()，
保证 `python app.py` 与 `python -m src.app` 两种方式行为完全一致（默认加载
models/resnet50_best.pth、监听 0.0.0.0:7860）。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.app import main  # noqa: E402  # 必须在 sys.path 调整之后再导入

if __name__ == "__main__":
    raise SystemExit(main())
