<h1 align="center">KU-GAD</h1>

<p align="center"><strong>Rethinking Semi-Supervised Graph Anomaly Detection<br>with Known–Unlabeled Discrimination</strong></p>

<p align="center">
  Ziyao Lin · Gaichao Li · Jinsong Chen · Kun He
</p>
<p align="center">
  Huazhong University of Science and Technology · Central China Normal University<br>
  <strong>Accepted at ICLR 2027</strong>
</p>
<p align="center">
  <a href="https://github.com/ziyao-lin/KU-GAD/stargazers"><img src="https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat&logo=github" alt="GitHub stars"></a>
  <a href="https://github.com/ziyao-lin/KU-GAD/forks"><img src="https://img.shields.io/github/forks/ziyao-lin/KU-GAD?style=flat&logo=github" alt="GitHub forks"></a>
  <a href="https://arxiv.org/abs/2612.36355"><img src="https://img.shields.io/badge/arXiv-2612.36355-b31b1b.svg?logo=arxiv" alt="arXiv:2612.36355"></a>
  <img src="https://img.shields.io/badge/ICLR-2027-6754B3" alt="ICLR 2027">
  <img src="https://img.shields.io/badge/Code-in%20preparation-blue" alt="Code in preparation">
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.36355">Paper</a> · <a href="https://arxiv.org/pdf/2612.36355">PDF</a>
  &nbsp; | &nbsp;
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp; | &nbsp;
  <a href="#overview">Overview</a> · <a href="#results">Results</a> · <a href="#citation">Citation</a>
</p>

---

This is the official repository for **KU-GAD**. The paper has been accepted at the International Conference on Learning Representations (ICLR 2027). The [preprint](https://arxiv.org/abs/2612.36355) is now available on arXiv. The reproducible implementation and experimental configurations are being prepared for public release.

## Overview

In semi-supervised graph anomaly detection, we often have only a small set of verified normal nodes and a large unlabeled population. Can the unlabeled population itself provide direct supervision for anomaly detection, without synthesizing anomalies?

KU-GAD revisits the problem from a distributional perspective. The unlabeled population is a mixture of normal and anomalous nodes. Under a fixed representation and representative known-normal sampling, the population-optimal balanced known–unlabeled discriminator preserves the ordering induced by the anomaly-to-normal likelihood ratio.

$$
p_U=(1-\pi_A)p_N+\pi_Ap_A,\qquad
s^*(z)=\log\frac{p_U(z)}{p_N(z)}
=\log\left(1-\pi_A+\pi_A\frac{p_A(z)}{p_N(z)}\right).
$$

For a positive anomaly proportion and where the density ratios are defined, the last expression is strictly increasing in the anomaly-to-normal likelihood ratio. This motivates learning anomaly rankings directly from known-normal and unlabeled nodes.

<p align="center">
  <img src="assets/figure1.png" alt="Figure 1. Overview of the KU-GAD framework" width="100%">
</p>
<p align="center"><em>Figure 1. KU-GAD framework: normal-calibrated responses, hop-sequence reader, and known–unlabeled objective.</em></p>

The framework comprises three main components:

- **Normal-calibrated responses.** Use the known-normal set as a statistical reference to calibrate node responses across propagation scales.
- **Hop-sequence reader.** A residual projector and graph Transformer adaptively combine evidence from multiple graph hops.
- **Known–unlabeled objective.** Directly discriminate verified normal nodes from unlabeled nodes, without synthetic anomalies or an estimate of the anomaly prevalence.

## Results

KU-GAD is evaluated on seven graph anomaly detection benchmarks. In the paper's main comparison, it achieves the highest reported AUROC and AUPRC among the compared methods on five of the six primary datasets.

| Dataset | AUROC ↑ | AUPRC ↑ |
|:---|---:|---:|
| Amazon | 90.46 | 73.93 |
| Photo | 94.92 | 80.59 |
| Elliptic | 90.68 | 76.91 |
| T-Finance | 89.01 | 71.00 |
| Tolokers | 73.45 | 43.54 |
| Questions | 58.43 | 5.45 |
| DGraph | 74.77 | 3.41 |

Values are percentages from Table 1 of the manuscript. The paper's baseline comparisons use reported results under the respective protocols; DGraph follows a distinct published evaluation protocol. Amazon is the exception among the six primary datasets.

## Availability

- **Paper:** [arXiv:2612.36355](https://arxiv.org/abs/2612.36355) · [PDF](https://arxiv.org/pdf/2612.36355).
- **2026-12-23:** arXiv v1 publicly available.
- **Code and configurations:** in preparation for public release.
- **Reproduction:** environment, dataset preparation, and evaluation instructions will accompany the implementation.

If you find this work relevant, a star can help you follow future releases.

## Citation

If KU-GAD is useful in your research, please cite the available arXiv preprint. It was accepted at ICLR 2027; the proceedings citation will be updated when official publication metadata becomes available.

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
