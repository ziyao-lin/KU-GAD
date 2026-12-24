<div align="center">

# KU-GAD

**基于已知—未标注判别的半监督图异常检测**

Ziyao Lin<sup>1</sup> · Gaichao Li<sup>1</sup> · Jinsong Chen<sup>2,&#42;</sup> · Kun He<sup>1,&#42;</sup>

<sup>1</sup> 华中科技大学 · <sup>2</sup> 华中师范大学

<sub><sup>&#42;</sup> 共同通讯作者</sub>

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.36355-b31b1b?style=flat)](https://arxiv.org/abs/2612.36355)
[![GitHub stars](https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

[论文](https://arxiv.org/abs/2612.36355) · [PDF](https://arxiv.org/pdf/2612.36355) · [快速开始](#快速开始) · [实验复现](docs/reproduction.md) · [English](README.md)

</div>

---

## 从已知的正常中学习什么是异常

想象一个包含数百万笔交易的金融网络。我们只知道少数参与者是可信的，
其他参与者均未标注。在没有欺诈样本标签的情况下，如何识别可疑行为？

KU-GAD 试图回答一个基础问题：**未标注数据本身能否提供异常检测的监督信号？**
我们不人为构造伪异常，也不事先假定异常比例，而是直接学习已知正常节点
与真实未标注节点之间的分布差异。

### 核心思路

在固定表示空间且正常参考具有代表性的条件下，最优已知—未标注判别函数
与异常相对于正常的似然比具有一致的排序关系。KU-GAD 将这一理论发现
转化为三个相互配合的设计。

![KU-GAD 方法框架：已知正常参考、正常校准的图响应、跳序列 Transformer 和已知—未标注判别。](assets/framework.png)

- **正常参考校准**：以已知正常节点为统计参考，校准不同尺度的图响应。
- **多尺度图信息融合**：通过多跳传播与跳序列 Transformer 捕获不同结构尺度的异常证据。
- **已知—未标注判别**：直接利用真实未标注数据学习，无需生成伪异常或估计异常比例。

上述理论具有明确的成立条件，并不保证任意图或任意正常参考样本都能达到同等效果；
论文通过实验进一步分析了这些收益与局限。

## 实验结果

KU-GAD 在涵盖金融反欺诈、推荐网络和异配图的七个数据集上开展实验。
在六个主要基准中，KU-GAD 在五个数据集上的 AUROC 和 AUPRC 均超过论文所比较的方法。
AUPRC 尤其适合观察罕见异常的检测效果：相比论文表 1 中的此前最佳值，
Photo、Elliptic 和 T-Finance 的 AUPRC 分别提高 **44.98、25.96 和 22.07 个百分点**。

| 数据集 | AUROC ↑ | AUPRC ↑ |
|:--|--:|--:|
| Amazon | 90.46 | 73.93 |
| Photo | 94.92 | 80.59 |
| Elliptic | 90.68 | 76.91 |
| T-Finance | 89.01 | 71.00 |
| Tolokers | 73.45 | 43.54 |
| Questions | 58.43 | 5.45 |
| DGraph | 74.77 | 3.41 |

<sub>论文表 1，单位为百分比。DGraph 使用独立的评估协议；以上是论文报告结果，不是新一轮独立复现实验。</sub>

## 从哪里开始

| 我想要… | 阅读入口 |
|:--|:--|
| 理解研究本身 | [论文原文](https://arxiv.org/abs/2612.36355) |
| 第一次运行代码 | [快速开始](#快速开始) |
| 复现论文中的指定表格、图或消融实验 | [复现指南](docs/reproduction.md) |
| 获取论文数据集 | [数据集指南](docs/datasets.md) |
| 在自己的图上应用或扩展 KU-GAD | [Python API](docs/api.md) |
| 使用 AI 编程助手协助科研 | [Agent 仓库指南](AGENTS.md) |

## 快速开始

需要 Python 3.10–3.12 和 PyTorch，无需 DGL、PyG 或实验追踪服务。
以下为 Linux CPU 安装方式；CUDA 等环境请参考[安装说明](docs/reproduction.md#1-install-and-check)。

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c requirements.txt
python main.py --dataset synthetic
```

合成示例无需下载数据或使用 GPU。

### 复现真实图实验

```bash
python main.py --dataset photo --prepare-only
python main.py --dataset photo --device cuda:0
python main.py --dataset photo --experiment ablation --device cuda:0
```

所有实验通过统一的 **`main.py`** 运行。真实基准默认使用五个论文拆分；
使用 `--seed 0` 可运行一个拆分，`--help` 查看所有参数。可公开取得的研究
分发数据在首次使用时缓存到 `dataset/`；Elliptic 和 DGraph 须遵循数据提供方的
要求手动获取，详见[数据集指南](docs/datasets.md)。

运行时会在交互式终端显示实验进度，默认在 `results/` 中生成 Markdown 报告与
CSV 结果；如需完整结构化科研审计信息，可加 `--json`。

**论文全部表格与实验的命令索引、结果解读、数据曲线及详细教学见[复现指南](docs/reproduction.md)。**

## 探索与扩展

```text
main.py             # 统一命令行入口
kugad/
  cli.py            # 实验命令调度
  calibration.py    # 正常参考统计和图传播
  model.py          # 投影器和跳序列 Transformer
  training.py       # 已知—未标注优化
  data.py           # 图加载、成员关系
  reporting.py      # Markdown 与 CSV 结果
  experiments/      # 配置选择、消融、敏感性、Oracle
configs/            # 论文超参数
dataset/            # 本地数据缓存，不随仓库分发
docs/               # 实验复现、数据获取、Python API
tests/              # CPU 回归测试
```

[Python API](docs/api.md) 提供无需基准数据文件的自定义图使用示例。
可以替换投影器或 Reader，修改图响应、引入自己的正常参考，但请保持普通训练
及配置选择与异常结果标签隔离。

## 复现验证

已按本版本实现的协议运行全部七个基准及论文配套实验。不同软硬件环境下的数值
并非完全一致，个别消融实验的效果方向发生变化。五个数据集已独立获取并核验；
Elliptic 和 DGraph 须在取得相应许可后手动获取。具体范围与限制见
[验证说明](docs/reproduction.md#verification-status)。欢迎通过
[GitHub Issues](https://github.com/ziyao-lin/KU-GAD/issues) 反馈问题或交流扩展思路。

## 论文引用

如果 KU-GAD 对你的研究有帮助，欢迎引用：

```bibtex
@misc{lin2026kugad,
  title         = {{KU-GAD}: Rethinking Semi-Supervised Graph Anomaly Detection with Known--Unlabeled Discrimination},
  author        = {Lin, Ziyao and Li, Gaichao and Chen, Jinsong and He, Kun},
  year          = {2026},
  eprint        = {2612.36355},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {Accepted at ICLR 2027}
}
```

代码许可见 [LICENSE](LICENSE)；第三方数据集遵守各自的使用条款。
