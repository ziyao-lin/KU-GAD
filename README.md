# KU-GAD

**Rethinking Semi-Supervised Graph Anomaly Detection with Known–Unlabeled Discrimination**

Ziyao Lin<sup>1</sup> · Gaichao Li<sup>1</sup> · Jinsong Chen<sup>2,&#42;</sup> · Kun He<sup>1,&#42;</sup>

<sup>1</sup> Huazhong University of Science and Technology · <sup>2</sup> Central China Normal University · <sup>&#42;</sup> Corresponding authors

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-256B76?style=flat)](https://arxiv.org/abs/2612.36355)
[![arXiv](https://img.shields.io/badge/arXiv-2612.36355-b31b1b?style=flat)](https://arxiv.org/abs/2612.36355)
[![Release](https://img.shields.io/github/v/release/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/releases)
[![GitHub stars](https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

**[Paper](https://arxiv.org/abs/2612.36355)** · **[Project page](https://ziyao-lin.github.io/en/research/ku-gad/)** · **[Quick start](#quick-start)** · **[Reproduction](docs/reproduction.md)** · [Datasets](docs/datasets.md) · [简体中文](README.zh-CN.md)

## Learning anomaly ranking from the unlabeled population

When only a small set of normal nodes is verified, the identities of anomalies are unknown. Yet the unlabeled population itself contains information about anomalous behavior. **KU-GAD turns this information into direct supervision for graph anomaly ranking.**

![KU-GAD framework with normal-calibrated multi-hop responses, a hop-sequence reader, and the known–unlabeled objective.](assets/framework.png)

*Figure 1. The KU-GAD framework.*

### A population perspective

Let $p_N$, $p_A$ and $p_U$ denote the normal, anomalous and unlabeled densities, with anomaly prevalence $0<\pi_A<1$. For a fixed graph representation and representative normal sampling, the population-optimal balanced discrimination score is

$$
s^*(z)=\log\frac{p_U(z)}{p_N(z)}
=\log\left[(1-\pi_A)+\pi_A\frac{p_A(z)}{p_N(z)}\right].
$$

Its ordering coincides with the anomaly-to-normal likelihood-ratio ordering. KU-GAD learns this ranking from the contrast between known-normal and unlabeled nodes, without estimating anomaly prevalence.

The framework realizes this principle through three components:

- **Normal-calibrated responses.** Express node features relative to the verified normal reference at each propagation scale.
- **Hop-sequence Transformer.** Aggregate anomaly-relevant information across structural scales.
- **Known–unlabeled discrimination.** Learn anomaly scores directly from population membership. Configuration selection likewise uses held-out membership.

## Results

KU-GAD outperforms the compared methods in both AUROC and AUPRC on **five of the six primary benchmarks**. Gains are particularly pronounced on Photo, Elliptic, T-Finance and Tolokers, especially in AUPRC; Questions shows a more modest gain and Amazon remains the exception. DGraph also shows strong performance under its distinct evaluation protocol.

<details open>
<summary><b>Table 1 · Benchmark comparison across seven datasets</b></summary>

[![Original Table 1: AUROC and AUPRC across seven graph anomaly detection benchmarks.](assets/results.png)](https://arxiv.org/pdf/2612.36355#page=8)

</details>

### The role of the normal reference

Sensitivity analyses study both the representativeness and the budget of the normal reference set. Severe reference bias impairs ranking performance, while increasing the reference budget generally improves detection.

| [Reference bias · Figure 2](docs/reproduction.md#reference-bias-table-7-and-figure-2) | [Reference budget · Figure 3](docs/reproduction.md#reference-budget-figure-3) |
|:---:|:---:|
| [![Change in AUROC under reference bias.](assets/reference-bias.png)](assets/reference-bias.png) | [![Reference budget sensitivity across six datasets.](assets/reference-budget.png)](assets/reference-budget.png) |

*Figures 2 and 3 from the paper. Click to enlarge.*

## Quick start

Run KU-GAD on **Photo**, a real recommendation graph with 7,535 nodes from the paper's benchmark suite.

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
conda env create -f environment.yml
conda activate kugad
python main.py --dataset photo --seed 0
```

The first run downloads Photo from its [benchmark distribution](docs/datasets.md) (about 17 MiB). It trains on CPU using the published configuration for one split and writes a Markdown report and CSV results to `results/`.

To use a GPU, add `--device cuda:0`; omit `--seed 0` to run all five paper splits. For the full experimental workflow and alternative environment setups, see the [reproduction guide](docs/reproduction.md).

## Reproduction

All KU-GAD experiments share the `main.py` entry point. The [reproduction guide](docs/reproduction.md) maps every experimental table and figure to its command, covering the main benchmarks, ablations, sensitivity analyses, configuration selection and Oracle controls.

- [Dataset sources](docs/datasets.md) — acquisition, formats and provider terms.
- [Extend KU-GAD](docs/reproduction.md#extending-ku-gad) — custom configurations and reusable model components.
- [Agent guide](AGENTS.md) — repository conventions for coding assistants.

## Citation

If KU-GAD is useful to your research, please cite our paper:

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

Code is released under the [MIT license](LICENSE). Questions and contributions are welcome via [GitHub Issues](https://github.com/ziyao-lin/KU-GAD/issues).
