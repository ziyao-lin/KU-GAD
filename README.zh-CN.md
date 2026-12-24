<h1 align="center">KU-GAD</h1>

<p align="center"><strong>基于已知—未标注判别的半监督图异常检测</strong></p>
<p align="center">
  林子垚 · 李改潮 · 陈劲松 · 何琨
</p>
<p align="center">
  华中科技大学 · 华中师范大学<br>
  <strong>ICLR 2027 录用论文</strong>
</p>
<p align="center">
  <a href="https://github.com/ziyao-lin/KU-GAD/stargazers"><img src="https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat&logo=github" alt="GitHub 星标"></a>
  <a href="https://github.com/ziyao-lin/KU-GAD/forks"><img src="https://img.shields.io/github/forks/ziyao-lin/KU-GAD?style=flat&logo=github" alt="GitHub Fork 数"></a>
  <a href="https://arxiv.org/abs/2612.36355"><img src="https://img.shields.io/badge/arXiv-2612.36355-b31b1b.svg?logo=arxiv" alt="arXiv:2612.36355"></a>
  <img src="https://img.shields.io/badge/ICLR-2027-6754B3" alt="ICLR 2027">
  <img src="https://img.shields.io/badge/Code-in%20preparation-blue" alt="代码正在准备">
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.36355">论文</a> · <a href="https://arxiv.org/pdf/2612.36355">PDF</a>
  &nbsp; | &nbsp;
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp; | &nbsp;
  <a href="#研究概述">研究概述</a> · <a href="#实验结果">实验结果</a> · <a href="#引用">引用</a>
</p>

---

本仓库为 **KU-GAD: Rethinking Semi-Supervised Graph Anomaly Detection with Known–Unlabeled Discrimination** 的官方项目仓库。论文已被 ICLR 2027 接收。[arXiv 预印本](https://arxiv.org/abs/2612.36355) 已正式公开。可复现的代码实现及实验配置正在整理，后续发布。

## 研究概述

现实场景中的半监督图异常检测通常只能利用少量已确认的正常节点，以及大量未标注节点。我们希望回答一个基础问题：在不合成异常样本的情况下，未标注数据本身能否直接提供异常检测的监督信号？

KU-GAD 从总体分布层面重新审视这一问题：未标注节点的总体分布是正常节点与异常节点分布的混合。在固定表示空间、已知正常样本具有代表性的条件下，理论上最优的平衡已知—未标注判别函数与异常相对于正常的似然比具有一致的排序关系。

$$
p_U=(1-\pi_A)p_N+\pi_Ap_A,\qquad
s^*(z)=\log\frac{p_U(z)}{p_N(z)}
=\log\left(1-\pi_A+\pi_A\frac{p_A(z)}{p_N(z)}\right).
$$

当异常比例为正且相应密度比有定义时，最优判别分数是异常与正常似然比的严格递增函数。因此，区分已知正常节点与未标注节点可以直接为异常排序提供监督依据。

<p align="center">
  <img src="assets/figure1.png" alt="图 1：KU-GAD 方法框架" width="100%">
</p>
<p align="center"><em>图 1. KU-GAD 框架：正常参考校准、多跳序列读取及已知—未标注判别目标。</em></p>

KU-GAD 包含三个核心设计：

- **正常参考校准：** 以已知正常节点为统计参考，对不同传播尺度下的节点响应进行校准。
- **多跳序列读取：** 通过残差投影器和图 Transformer，自适应融合多跳图结构中的异常证据。
- **已知—未标注判别学习：** 直接利用已知正常节点与未标注节点之间的分布差异学习异常评分，无需合成异常样本或预先估计异常节点比例。

## 实验结果

论文在七个图异常检测基准数据集上进行评估。在六个主要数据集中的五个上，KU-GAD 的 AUROC 与 AUPRC 均优于论文所比较方法的报告结果。

| 数据集 | AUROC ↑ | AUPRC ↑ |
|:---|---:|---:|
| Amazon | 90.46 | 73.93 |
| Photo | 94.92 | 80.59 |
| Elliptic | 90.68 | 76.91 |
| T-Finance | 89.01 | 71.00 |
| Tolokers | 73.45 | 43.54 |
| Questions | 58.43 | 5.45 |
| DGraph | 74.77 | 3.41 |

数值以百分比表示，来自论文表 1。基线比较采用论文中收集的各方法报告结果，DGraph 使用单独的已发表评估协议；六个主要数据集中的例外是 Amazon。

## 发布计划

- **论文：** [arXiv:2612.36355](https://arxiv.org/abs/2612.36355) · [PDF](https://arxiv.org/pdf/2612.36355)。
- **2026-12-23：** arXiv v1 正式公开。
- **代码及实验配置：** 正在整理，后续公开。
- **复现说明：** 将随代码发布环境配置、数据准备与评估说明。

如果你对这项工作感兴趣，欢迎 Star 本仓库以关注后续更新。

## 引用

如果 KU-GAD 对你的研究有所帮助，欢迎引用目前已公开的 arXiv 预印本。论文已被 ICLR 2027 接收，正式会议论文集信息发布后将更新引用。

```bibtex
@misc{lin2026kugad,
  title         = {{KU-GAD}: Rethinking Semi-Supervised Graph Anomaly Detection with Known--Unlabeled Discrimination},
  author        = {Lin, Ziyao and Li, Gaichao and Chen, Jinsong and He, Kun},
  year          = {2026},
  eprint        = {2612.36355},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.36355},
  note          = {Accepted at ICLR 2027}
}
```
