# 数据目录说明

> 负责人：B。数据集不入库（体积大），用网盘 / Release 分发，助教按本文档能一键复现。

## 目录结构

```
data/
├── raw/                 # 原始抓取数据，保持不动
├── train/  rat/  ox/ ... # 2400 张
├── val/    rat/  ox/ ... # 300 张
├── test/   rat/  ox/ ... # 300 张
└── split.json           # 划分清单（唯一口径，禁止各人重划）
```

## 类别与顺序（与 `configs/base.yaml` 一致，不要改顺序）

| id | 目录名 | 中文 | 目标数量 |
| --- | --- | --- | --- |
| 0 | rat | 鼠 | 250 |
| 1 | ox | 牛 | 250 |
| 2 | tiger | 虎 | 250 |
| 3 | rabbit | 兔 | 250 |
| 4 | dragon | 龙 | 250 |
| 5 | snake | 蛇 | 250 |
| 6 | horse | 马 | 250 |
| 7 | goat | 羊 | 250 |
| 8 | monkey | 猴 | 250 |
| 9 | rooster | 鸡 | 250 |
| 10 | dog | 狗 | 250 |
| 11 | pig | 猪 | 250 |

合计 3000 张（8:1:1 → 训练 2400 / 验证 300 / 测试 300），每类 250 张。

## split.json 格式

```json
{
  "version": 1,
  "seed": 42,
  "per_class": 250,
  "classes": ["rat", "ox", "..."],
  "counts": {"train": 2400, "val": 300, "test": 300},
  "split": {
    "train": [{"path": "train/rat/rat_0001.jpg", "label": 0, "class": "rat"}],
    "val":   [{"path": "val/rat/rat_0001.jpg", "label": 0, "class": "rat"}],
    "test":  [{"path": "test/rat/rat_0001.jpg", "label": 0, "class": "rat"}]
  },
  "sha256": "1096b712…",
  "created_at": "2026-12-11 13:15:20"
}
```

`path` 相对 `data/` 目录。`sha256` 对 `split` 排序后计算，任何人改动划分都会对不上，用来证明"没有重划"。

## 采集与合规（B 在报告“四.2 数据方案”里要写清）

1. **主数据**：Kaggle elderyouth/chinese-zodiac-signs（12 类 8508 张，Udacity AI Track 练习赛同款）。
   来源清单见 data/sources.csv，报告按 GB/T 7714 引用数据集主页；
2. **补充**：按类中英关键词自查采集（scripts/crawl.py），补稀缺类与写实样本，
   每条记录 URL、站点、抓取日期；
3. 去重：MD5 精确去重 + 感知哈希（pHash）阈值 6，重复图只留分辨率最高的一张；
4. 清洗：剔除多主体、纯色占位卡、白底截图/文字卡片（近白像素 >62%）、大面积水印、
   分辨率 < 128px；水印另跑 watermark.py 打分，只人工复核前 8%；
5. 人工抽检 100 张，记录写 data/qa_sample.csv；
6. 每类取 250 张入库（不足则全取），8:1:1 分层划分，seed=42 定版后不改；
7. 只用于课程作业，不再分发原始图片。

## 数据分发与放置（队友与助教看这里）

数据集**不入库**（771 MB，超过 GitHub 单文件 100 MB 限制），按下面两种方式获取：

1. **群文件 / 网盘**：下载 zodiac_data_3000.zip（771 MB）；
2. **GitHub Releases**：仓库右侧 Releases → dataset-v1 → 下载附件（推荐给助教）。

放置方法：

`
解压 zodiac_data_3000.zip
得到 train/ val/ test/ 三个文件夹（每类 200/25/25，共 3000 张）
把它们放到仓库根目录的 data/ 下，与 split.json 同级
`

验证：

`ash
python -m src.data
# 应打印：总数 3000 张 {'train': 2400, 'val': 300, 'test': 300}
#         每类 200/25/25，以及一个 (32, 3, 224, 224) 的 batch
`

> 只放 split.json 不放图片时，python -m src.data 会报“找不到图片”，
> 因为 split.json 只是路径清单，不含图片本身。
