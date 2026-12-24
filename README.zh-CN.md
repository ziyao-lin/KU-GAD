# KU-GAD

**基于已知—未标注判别的半监督图异常检测**

Ziyao Lin<sup>1</sup> · Gaichao Li<sup>1</sup> · Jinsong Chen<sup>2,&#42;</sup> · Kun He<sup>1,&#42;</sup>

<sup>1</sup> 华中科技大学 · <sup>2</sup> 华中师范大学 · <sup>&#42;</sup> 共同通讯作者

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.36355-b31b1b?style=flat)](https://arxiv.org/abs/2612.36355)
[![GitHub stars](https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

[论文](https://arxiv.org/abs/2612.36355) · [快速开始](#快速开始) · [实验复现](docs/reproduction.md) · [English](README.md)

## 从已知的正常中学习什么是异常

当一个网络中只有少量已确认的正常节点时，我们能否识别其中的异常行为？
**KU-GAD 直接从未标注数据的总体分布中学习**，无需人为生成伪异常，也无需估计异常比例。

![KU-GAD 方法框架：正常参考校准、多跳图响应、跳序列 Transformer 与已知—未标注判别。](assets/framework.png)

在固定表示空间且正常参考具有代表性的条件下，最优已知—未标注判别函数与异常相对于正常的似然比具有一致的排序关系。KU-GAD 将这一理论洞见与正常参考校准、多尺度图信息的自适应融合相结合。

## 实验结果

在六个主要基准中，KU-GAD 在五个数据集上的 AUROC 与 AUPRC 均超过论文所比较的方法。Photo、Elliptic 和 T-Finance 上的 AUPRC 相比此前最佳报告值分别提升 **44.98、25.96 和 22.07 个百分点**。

[![原论文表 1：七个图异常检测基准上的 AUROC 与 AUPRC。](assets/results.png)](https://arxiv.org/pdf/2612.36355#page=8)

*原论文表 1，保留完整的基线结果与表注。DGraph 采用独立的评估协议。*

## 快速开始

使用 [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html)：

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
conda env create -f environment.yml
conda activate kugad
python main.py --dataset synthetic
```

示例可在 CPU 上运行，无需下载数据。若需选择特定的 PyTorch CPU/CUDA 版本，或不使用 Conda，请参阅[安装指南](docs/reproduction.md#1-install-and-check)。

## 实验复现

KU-GAD 的各项实验均通过 `main.py` 运行。完整的主表复现、消融、敏感性分析、选参实验命令和结果解读方式，请参阅[实验复现指南](docs/reproduction.md)。

- [数据集](docs/datasets.md)：从原始提供者获取基准数据。
- [Python API](docs/api.md)：在自己的图上使用 KU-GAD 或扩展模型。
- [Agent 指南](AGENTS.md)：供 AI 编程助手参考的仓库规范。

已使用真实数据运行发布的实验协议，但数值复现精度存在差异，且两个数据集需要手动获取。详见[复现验证说明](docs/reproduction.md#verification-status)。

## 引用

如果 KU-GAD 对您的研究有帮助，欢迎引用：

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

代码使用 [MIT 许可证](LICENSE)，第三方数据集遵循各自授权条款。欢迎通过 [GitHub Issues](https://github.com/ziyao-lin/KU-GAD/issues) 提问或贡献。
