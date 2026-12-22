# 12 生肖识别 · 12-Zodiac Recognition

《人工智能基础》课程分组专题研究（6 人 / 组，12 生肖识别，数据集 ≥1500 张）。

用三个模型（自建 CNN 基线 + VGG16 迁移 + ResNet50 迁移）做 12 类生肖图像分类，重点不在"跑出一个准确率"，而在**把数据、模型、调参、评估、演示这条链讲清楚**——答辩 18 分钟、每人 3 分钟，报告 8–15 页。

| 项目 | 现状 |
| --- | --- |
| 阶段 | 第 15 周：B/C/D/E/F 主体、四组消融与报告草稿已完成；补齐组号/成员/公网地址后导出终稿并提交 |
| 数据集 | 12 类 × 250 张 = 3000 张，`split.json` / 来源清单 / 抽检表已入库（图片获取见 [data/README.md](data/README.md)） |
| 模型 | 3 个（2 个经典 CNN + 1 个自建基线）；**最终识别使用 ResNet50**（见下）；权重与结果见 [Release models-v1](https://github.com/kylin777618/12-zodiac-recognition/releases/tag/models-v1) |
| 答辩 | 第 14–16 周，每人 160–180 秒 |
| 报告提交 | 第 16 周周五 22:00 前，`AI报告-8点班-XX组-12生肖识别.pdf` |

## 最终识别模型

本项目最终识别使用三个模型中验证/测试指标最好的 **ResNet50**（`models/resnet50_best.pth`）：

| 模型 | 验证 Acc | 测试 Acc | macro F1 | 角色 |
| --- | ---: | ---: | ---: | --- |
| baseline_cnn | 42.00% | 43.67% | 42.80% | 自建基线 |
| vgg16 | 87.00% | 86.33% | 86.24% | 迁移对比 |
| **resnet50** | **92.33%** | **91.33%** | **91.35%** | **最终识别模型（Demo 默认权重）** |

> 选型依据：在统一 `data/split.json` 下，ResNet50 的验证 Acc、测试 Acc 和 macro F1 均为三个模型中最高；因此最终识别与 Demo 统一使用 `models/resnet50_best.pth`，`baseline_cnn` 与 `vgg16` 保留作对比和消融。三个权重均见 [Release models-v1](https://github.com/kylin777618/12-zodiac-recognition/releases/tag/models-v1)。

## 快速开始

```bash
# 1) 环境（建议 Python 3.10+）
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
python scripts/check_env.py                          # 生成《实验环境表》一行

# 2) 数据（见 data/README.md，放到 data/train、data/val、data/test）
python -m src.train --model baseline_cnn             # 需先按 data/README.md 放入数据
python -m src.evaluate                              # 统一评估三个模型，生成图 5/6/7 与模型对比.csv
python -m src.app                                   # 默认加载最终识别模型 ResNet50（Gradio 演示）
```

> 核心模块 `src/data.py`、`src/models.py`、`src/train.py`、`src/tune.py`、`src/evaluate.py`、`src/app.py` 均已实现；三模型对比与 A2/A3/A4 四组消融均已完成（见 `docs/模型对比总表.md` 与 `results/消融实验.csv`）。各模块负责人与验收标准见文件头与任务清单。

## 本地桌面启动

本机桌面已创建快捷方式 `十二生肖识别.lnk`（实际位于 `D:\zhuomian\十二生肖识别.lnk`）。双击后：

1. 自动检查本机 `127.0.0.1:7860` 上是否已有识别服务；
2. 若没有，则在本地启动 `python -m src.app --port 7860`，加载默认的 ResNet50；
3. 服务就绪后自动打开浏览器页面；
4. 启动器窗口显示服务状态，可点击“打开识别页面 / 停止服务 / 退出”；**关闭启动器窗口会停止服务**。

> 浏览器兼容说明：本机在受限的 `pythonw` 进程里无法用默认的联想浏览器（SLBrowser）打开页面，且 Chrome/Edge 的日常用户数据目录会报权限错误。启动器会优先打开一个**独立的 Chrome 应用窗口**：只加载 `http://127.0.0.1:7860`，使用仓库上级 `.demo_state\browser_profile_chrome` 的专用 profile，不读取日常浏览器数据；由于本机目录权限限制，该进程带有 `--no-sandbox`（窗口仅用于访问本机识别页面）。没有 Chrome 时才回退到 Edge 或系统默认浏览器。

不通过快捷方式时，也可以在仓库根目录运行：

```powershell
.\.venv\Scripts\pythonw.exe scripts\demo_launcher.py   # 图形启动器
.\.venv\Scripts\python.exe  scripts\demo_launcher.py --status
.\.venv\Scripts\python.exe  scripts\demo_launcher.py --stop
```

启动器只监听本机回环地址 `127.0.0.1`，不需要公网部署；运行日志在仓库上级目录的 `.demo_state\`。`scripts\demo_launcher.py` 和 `assets\zodiac_launcher.ico` 可随仓库迁移，桌面快捷方式可在新机器上重新创建。

## 目录结构

```
├─ configs/base.yaml        全局口径（类别顺序、划分、超参、调参网格）
├─ src/
│  ├─ config.py             配置加载（组长维护，唯一口径入口）
│  ├─ data.py               数据与增强（已实现）   ← B
│  ├─ models.py             三个模型与冻结策略（已实现） ← C / D
│  ├─ train.py              训练循环与日志（已实现） ← C / D
│  ├─ tune.py               12 组调参驱动（已实现） ← D
│  ├─ evaluate.py           指标、混淆矩阵、曲线（已实现） ← E
│  └─ app.py                Gradio 演示（已实现）  ← F
├─ scripts/check_env.py     环境体检
├─ scripts/demo_launcher.py 本地桌面启动器（启动/停止/状态）
├─ assets/zodiac_launcher.ico 桌面快捷方式图标
├─ docs/                    技术路线、口径、进度、报告大纲、答辩讲稿
├─ data/  models/  results/ 数据、权重、图表（默认不入库）
└─ .github/workflows/ci.yml 每次 push 跑语法检查 + 配置校验
```

## 六人分工（一人一模块，同时是他那 3 分钟的陈述与报告章节）

| 成员 | 模块 | 答辩棒次 | 报告章节 |
| --- | --- | --- | --- |
| 组长 | 技术路线、口径、对比总表、统稿与提交 | 第 1 棒 项目名称与思路 | 封面、四.1、六 |
| B | 数据工程（3000 张、8:1:1、增强） | 第 2 棒 数据规模与划分 | 二、四.2 |
| C | 自建 CNN 基线 + 实验环境 | 第 3 棒 模型与网络结构 | 四.3、五.1 |
| D | VGG16 / ResNet50 迁移 + 12 组调参 | 第 4 棒 结构改造 | 四.3、超参表 |
| E | 指标、混淆矩阵、错误分析 | 第 5 棒 超参、时长、对比结论 | 四.4、五.2、五.3 |
| F | 文献、Demo、规范与 AI 声明 | 第 6 棒 现场运行 | 三、七、附录 B |

任务清单按人拆分在 [docs/任务清单.md](docs/任务清单.md)，GitHub Issues 里同步了一份可勾选的版本。

## 关键文档

- [技术路线图](docs/技术路线.md) —— 从输入到演示的完整链路，答辩第 1 棒照着讲
- [统一技术口径](docs/统一技术口径.md) —— 六个人并行的前提，改口径要组长点头
- [模型对比总表](docs/模型对比总表.md) —— 答辩与报告共用的唯一数据源
- [消融实验.csv](results/消融实验.csv) —— A1–A4 完整结果及对应日志、权重路径
- [成员 D 交接说明](docs/成员D_交接说明.md) —— 两个迁移模型的参数、权重、日志与使用方式
- [成员 D 报告稿](docs/成员D_报告稿.md) —— 报告"四.3 经典 CNN 迁移改进"初稿
- [成员 C 报告稿](docs/成员C_报告稿.md) —— 报告"四.3 基线部分"与"五.1 实验环境"初稿
- [成员 E 报告稿](docs/成员E_报告稿.md) —— 报告"四.4/五.2/五.3"初稿
- [E 交付文档](docs/任务E_交付文档.md) —— E 的评估代码、结果与待补跑说明
- [第 5 棒讲稿](docs/答辩/第5棒_成员E讲稿.md) —— 答辩第 5 棒讲稿
- [成员 F 报告稿](docs/成员F_报告稿.md) —— Demo 使用说明、报告"三/七/附录 B"与录屏说明
- [第 6 棒讲稿](docs/答辩/第6棒_成员F讲稿.md) —— 现场演示与答辩第 6 棒讲稿
- [实验环境表](results/环境表.md) —— `scripts/check_env.py` 生成的环境信息
- [模型权重说明](models/README.md) —— 权重文件名、SHA256 与 Release 下载方式
- [执行顺序](docs/执行顺序.md) —— 谁在第几步做什么，含"等数据时先干什么"
- [进度计划](docs/进度计划.md) —— 四周倒排，含"抽到第 14 周答辩"的应急预案
- [报告大纲](docs/报告大纲.md) —— 按评分维度分配篇幅与责任人
- [答辩六棒与讲稿](docs/答辩/六棒分工与计时.md) —— 每人 160–180 秒的台词骨架
- [提交清单](docs/提交清单.md) —— 命名、邮件、迟交扣分，逐项打勾
- [协作规则](CONTRIBUTING.md)
- [最终报告草稿 DOCX](report/AI报告-8点班-XX组-12生肖识别-草稿.docx) —— 待填组号、成员、公网地址与日期
- [最终报告草稿 PDF](report/AI报告-8点班-XX组-12生肖识别-草稿.pdf) —— 正文 11 页，合计 15 页
- [专题研究报告 DOCX](report/专题研究报告-基于卷积神经网络的十二生肖图像识别.docx) —— 含摘要、目录、文献综述、讨论与开放集风险分析；项目组/成员待填
- [专题研究报告 PDF](report/专题研究报告-基于卷积神经网络的十二生肖图像识别.pdf) —— 21 页，14 条参考文献，按本地运行方式描述

## 学术诚信

数据来源、参考代码、预训练权重在报告与 README 中逐项标注；AI 辅助使用情况在报告附录 B 如实声明。数字全部来自 `results/logs/` 的训练日志，不接受手改表格。
