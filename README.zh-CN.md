# KU-GAD

**基于已知—未标注判别的半监督图异常检测**

Ziyao Lin<sup>1</sup> · Gaichao Li<sup>1</sup> · Jinsong Chen<sup>2,&#42;</sup> · Kun He<sup>1,&#42;</sup>

<sup>1</sup> 华中科技大学 · <sup>2</sup> 华中师范大学 · <sup>&#42;</sup> 共同通讯作者

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-256B76?style=flat)](https://arxiv.org/abs/2612.36355)
[![arXiv](https://img.shields.io/badge/arXiv-2612.36355-b31b1b?style=flat)](https://arxiv.org/abs/2612.36355)
[![Release](https://img.shields.io/github/v/release/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/releases)
[![GitHub stars](https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

**[论文](https://arxiv.org/abs/2612.36355)** · **[项目主页](https://ziyao-lin.github.io/research/ku-gad/)** · **[快速开始](#快速开始)** · **[实验复现](docs/reproduction.md)** · [数据集](docs/datasets.md) · [English](README.md)

## 从未标注总体中学习异常排序

当图中只有少量已确认的正常节点时，我们无法直接知道哪些节点是异常的。然而，未标注数据的总体分布仍蕴含异常信息。**KU-GAD 将这一分布信息转化为异常排序的直接监督信号。**

![KU-GAD 方法框架：正常校准的多跳响应、跳序列读取器与已知—未标注目标。](assets/framework.png)

*图 1：KU-GAD 方法框架。*

### 总体分布视角

令 $p_N, p_A, p_U$ 分别表示正常、异常及未标注节点的密度，异常比例为 $0<\pi_A<1$。在固定图表示空间且正常参考具有代表性的条件下，总体最优平衡判别分数为

$$
s^*(z)=\log\frac{p_U(z)}{p_N(z)}
=\log\left[(1-\pi_A)+\pi_A\frac{p_A(z)}{p_N(z)}\right].
$$

该函数与异常相对于正常的似然比具有一致的排序关系。KU-GAD 利用已知正常节点与未标注节点的分布差异学习异常排序，无需估计异常比例。

框架通过三个核心设计实现这一原理：

- **正常校准的图响应**：在不同传播尺度下，通过已知正常节点构建相对正常模式的表示。
- **跳序列 Transformer**：自适应地聚合不同结构尺度的异常证据。
- **已知—未标注判别**：直接利用总体成员关系学习异常评分，模型配置选择同样基于留出的成员关系。

## 实验结果

在六个主要基准中的 **五个数据集**上，KU-GAD 的 AUROC 与 AUPRC 均超过论文所比较的方法。Photo、Elliptic、T-Finance 和 Tolokers 的提升较为明显，尤其是 AUPRC；Questions 的提升相对有限，而 Amazon 为例外。采用独立评估协议的 DGraph 同样表现良好。

<details open>
<summary><b>表 1 · 七个图异常检测基准的完整对比结果</b></summary>

[![原论文表 1：七个图异常检测基准上的 AUROC 与 AUPRC。](assets/results.png)](https://arxiv.org/pdf/2612.36355#page=8)

</details>

### 正常参考的重要性

敏感性实验研究了正常参考的代表性与样本预算。严重的正常样本选择偏差会损害异常排序，而增加参考预算通常能够提升检测性能。

| [正常参考偏差 · 图 2](docs/reproduction.md#reference-bias-table-7-and-figure-2) | [正常参考预算 · 图 3](docs/reproduction.md#reference-budget-figure-3) |
|:---:|:---:|
| [![不同参考偏差下的 AUROC 变化。](assets/reference-bias.png)](assets/reference-bias.png) | [![六个基准的参考预算敏感性。](assets/reference-budget.png)](assets/reference-budget.png) |

*原论文图 2 与图 3，点击查看大图。*

## 快速开始

在论文基准中包含 7,535 个节点的真实推荐图 **Photo** 上体验 KU-GAD。

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
conda env create -f environment.yml
conda activate kugad
python main.py --dataset photo --seed 0
```

首次运行会从[基准数据提供者](docs/datasets.md)自动下载 Photo（约 17 MiB），在 CPU 上使用论文配置完成一个 split 的训练，在 `results/` 下生成 Markdown 报告及 CSV 结果。

添加 `--device cuda:0` 可使用 GPU，省略 `--seed 0` 则运行论文的全部五个 split。完整的实验流程及其他环境配置方式见[复现指南](docs/reproduction.md)。

## 实验复现

KU-GAD 的全部实验统一通过 `main.py` 运行。[论文实验复现指南](docs/reproduction.md)逐一对应主表、消融实验、敏感性分析、配置选择与 Oracle 控制实验。

- [数据集](docs/datasets.md)：数据获取、格式与授权。
- [扩展 KU-GAD](docs/reproduction.md#extending-ku-gad)：自定义配置与可复用模块。
- [Agent 指南](AGENTS.md)：供 AI 编程助手参考的仓库规范。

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

代码使用 [MIT 许可证](LICENSE)，欢迎通过 [GitHub Issues](https://github.com/ziyao-lin/KU-GAD/issues) 提问或贡献。
