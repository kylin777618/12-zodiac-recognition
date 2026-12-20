# 结果目录

| 文件 | 产出人 | 说明 |
| --- | --- | --- |
| `logs/{model}_{tag}.jsonl` | C | 每轮 loss / acc / lr，训练曲线由它画 |
| `{model}_curve.png` | C、E | 损失与准确率曲线 |
| `fig1_technical_route.png` | 组长 | 技术路线图 |
| `fig2_samples.png`、`fig3_class_dist.png` | B | 12 类样本示例、类别分布与划分 |
| `fig4_baseline_arch.png` | C | 自建 4 层 CNN 结构示意图 |
| `fig5_curves.png` | E | 三个模型训练/验证曲线 |
| `fig6_confusion.png`、`confusion_{model}.png` | E | 混淆矩阵（最优模型 / 各模型） |
| `fig7_errors.png`、`每类指标三线表.md` | E | 错误案例、每类 P/R/F1 |
| `fig8_demo.png`、`demo_example*.png`、`12生肖识别-Demo备份.mp4` | F | Demo 截图、示例图与录屏备份 |
| `环境表.md` | C | 实验环境表 |
| `模型对比.csv` | E | 三个模型的验证/测试指标（报告表 4） |
| `消融实验.csv` | E | A1–A4 消融结果与日志、权重路径（报告表 5） |
| `调参记录.csv`、`表3_调参记录.md` | D | 24 组调参记录（报告表 2） |

命名规范：图 `fig{序号}_{内容}.png`，正文引用时编号必须与报告一致。
