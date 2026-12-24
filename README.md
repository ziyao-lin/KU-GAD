# KU-GAD

**Rethinking Semi-Supervised Graph Anomaly Detection with Known–Unlabeled Discrimination**

Ziyao Lin<sup>1</sup> · Gaichao Li<sup>1</sup> · Jinsong Chen<sup>2,&#42;</sup> · Kun He<sup>1,&#42;</sup>

<sup>1</sup> Huazhong University of Science and Technology · <sup>2</sup> Central China Normal University · <sup>&#42;</sup> Corresponding authors

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.36355-b31b1b?style=flat)](https://arxiv.org/abs/2612.36355)
[![GitHub stars](https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

[Paper](https://arxiv.org/abs/2612.36355) · [Quick start](#quick-start) · [Reproduction](docs/reproduction.md) · [简体中文](README.zh-CN.md)

## Learning what is abnormal from what is known to be normal

Can we detect anomalous behavior in a network when only some normal nodes are labeled?
**KU-GAD learns directly from the unlabeled population**, without generating synthetic anomalies or estimating how many anomalies there are.

![KU-GAD framework: normal-reference calibration, multi-hop graph responses, hop-sequence Transformer, and known–unlabeled discrimination.](assets/framework.png)

With representative normal references and a fixed representation, the optimal known–unlabeled discriminator preserves the anomaly-to-normal likelihood-ratio ranking. KU-GAD combines this insight with normal-reference calibration and adaptive fusion of graph information across multiple scales.

## Results

KU-GAD leads the compared methods on both AUROC and AUPRC in five of the six primary benchmarks. Its AUPRC improves by **44.98, 25.96 and 22.07 percentage points** over the best prior values on Photo, Elliptic and T-Finance, respectively.

[![Original Table 1 from the paper: AUROC and AUPRC across seven benchmarks.](assets/results.png)](https://arxiv.org/pdf/2612.36355#page=8)

*Table 1 from the paper, including the original baseline results and caption. DGraph follows a separate evaluation protocol.*

## Quick start

With [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html):

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
conda env create -f environment.yml
conda activate kugad
python main.py --dataset synthetic
```

The demo runs on CPU without downloading data. For a different PyTorch CPU/CUDA wheel or installation without Conda, see the [installation guide](docs/reproduction.md#1-install-and-check).

## Reproducibility

All KU-GAD experiments use `main.py`. Follow the [reproduction guide](docs/reproduction.md) for every paper table, ablation, sensitivity analysis, and configuration-selection experiment, with commands and instructions for interpreting results.

- [Datasets](docs/datasets.md) — obtain benchmark data from upstream providers.
- [Python API](docs/api.md) — use KU-GAD on your own graph or extend the model.
- [Agent guide](AGENTS.md) — repository conventions for coding assistants.

The released protocols were exercised on real data. Numerical agreement varies, and two benchmarks require manual data access. See the [verification status](docs/reproduction.md#verification-status).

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

Code is released under the [MIT license](LICENSE). Third-party datasets retain their own terms. Questions and contributions are welcome via [GitHub Issues](https://github.com/ziyao-lin/KU-GAD/issues).
