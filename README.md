<div align="center">

# KU-GAD

**Rethinking Semi-Supervised Graph Anomaly Detection with Known–Unlabeled Discrimination**

Ziyao Lin<sup>1</sup> · Gaichao Li<sup>1</sup> · Jinsong Chen<sup>2,&#42;</sup> · Kun He<sup>1,&#42;</sup>

<sup>1</sup> Huazhong University of Science and Technology · <sup>2</sup> Central China Normal University

<sub><sup>&#42;</sup> Corresponding authors</sub>

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.36355-b31b1b?style=flat)](https://arxiv.org/abs/2612.36355)
[![GitHub stars](https://img.shields.io/github/stars/ziyao-lin/KU-GAD?style=flat)](https://github.com/ziyao-lin/KU-GAD/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](LICENSE)

[Paper](https://arxiv.org/abs/2612.36355) · [PDF](https://arxiv.org/pdf/2612.36355) · [Quick start](#quick-start) · [Experiments](docs/reproduction.md) · [简体中文](README.zh-CN.md)

</div>

---

## Learning what is abnormal from what is known to be normal

Imagine a financial network that contains millions of transactions. A small
number of participants have been verified as trustworthy, but the remaining
participants are unlabeled. How can we identify suspicious behavior without
examples of fraud?

KU-GAD asks whether the **unlabeled population itself** can provide a useful
supervision signal. Rather than inventing negative examples or estimating
the proportion of anomalies, it learns to distinguish verified normal nodes
from the observed unlabeled population.

### The idea

Under a fixed representation and representative normal sampling, the optimal
known–unlabeled discriminator preserves the ordering of the anomaly-to-normal
likelihood ratio. This observation motivates a simple graph detector with
three complementary components.

![KU-GAD framework: known-normal reference, normal-calibrated graph responses, hop-sequence Transformer and known–unlabeled discrimination.](assets/framework.png)

- **Calibrate against normality.** Use verified normal nodes as the statistical
  reference for graph responses.
- **Look across graph scales.** Capture different neighborhood contexts with
  multi-hop propagation and a Transformer over the hop sequence.
- **Learn from observed data.** Optimize known-normal versus unlabeled
  membership without synthetic anomalies or a predefined anomaly proportion.

The representation and reference quality matter: the theory is conditional,
not a guarantee for every graph or every labeled subset. The paper studies
both the benefits and limitations empirically.

## Results

KU-GAD is evaluated on seven benchmarks spanning fraud, financial networks,
recommendation and heterophilous graphs. In five of the six primary datasets,
it achieves the highest reported AUROC and AUPRC among the compared methods.
AUPRC is particularly informative when anomalies are rare: compared with the
best prior values in Table 1, KU-GAD improves AUPRC by **44.98**, **25.96**,
and **22.07 percentage points** on Photo, Elliptic and T-Finance.

| Dataset | AUROC ↑ | AUPRC ↑ |
|:--|--:|--:|
| Amazon | 90.46 | 73.93 |
| Photo | 94.92 | 80.59 |
| Elliptic | 90.68 | 76.91 |
| T-Finance | 89.01 | 71.00 |
| Tolokers | 73.45 | 43.54 |
| Questions | 58.43 | 5.45 |
| DGraph | 74.77 | 3.41 |

<sub>Paper Table 1, percentages. DGraph follows its own evaluation protocol. These are paper-reported results, not a new independent benchmark replay.</sub>

## Start here

| I want to… | Where to go |
|:--|:--|
| Understand the research | [Read the paper](https://arxiv.org/abs/2612.36355) |
| Run the code for the first time | [Quick start](#quick-start) |
| Reproduce a table, figure, or ablation from the paper | [Reproduction guide](docs/reproduction.md) |
| Obtain the benchmark datasets | [Data guide](docs/datasets.md) |
| Use KU-GAD on my graph or extend its architecture | [Python API](docs/api.md) |
| Work with an AI coding assistant | [Repository guide for agents](AGENTS.md) |

## Quick start

Python 3.10–3.12 and PyTorch. No DGL, PyG, or experiment-tracking service
is required. The following commands use Linux CPU wheels; for CUDA or
other platforms see the [environment guide](docs/reproduction.md#1-install-and-check).

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c requirements.txt
python main.py --dataset synthetic
```

The synthetic example runs without downloading any dataset.

### Reproduce a real experiment

```bash
python main.py --dataset photo --prepare-only
python main.py --dataset photo --device cuda:0
python main.py --dataset photo --experiment ablation --device cuda:0
```

All experiments use **one entry point**, `main.py`. Benchmark runs default
to five paper splits; add `--seed 0` for one split. Use `--help` to see
available parameters. Data are cached under `dataset/` when available from
the named public research distribution; Elliptic and DGraph require manual
acquisition and upstream conditions. See the [data guide](docs/datasets.md).

Each completed run displays a summary and produces a readable
Markdown report and CSV tables under `results/`. Interactive runs also show progress bars. Add `--json` if you need
the full structured result and scientific audits.

**For the complete paper experiment index, exact commands, result
interpretation and example curves, visit [the reproduction guide](docs/reproduction.md).**

## Explore and extend KU-GAD

```text
main.py             # Single command-line entry point
kugad/
  cli.py            # Experiment command routing
  calibration.py    # Normal-reference statistics and graph propagation
  model.py          # Projector and hop-sequence Transformer
  training.py       # Known/unlabeled optimization
  data.py           # Graph loading and membership
  reporting.py      # Markdown and CSV results
  experiments/      # Configuration selection, ablations, sensitivity, Oracle
configs/            # Frozen paper configurations
dataset/            # Local data cache, not distributed
docs/               # Reproduction, dataset sources, Python API
tests/              # CPU regression tests
```

The [Python API](docs/api.md) can score your own graph without loading any
benchmark file. Replace a projector or reader, change the graph responses,
or use your own normal reference; keep evaluation outcomes separate from
ordinary training and configuration selection.

## Reproducibility

All seven benchmarks and the paper's supporting experiments were run using
the released protocol. Exact numerical replay is not guaranteed across
software and hardware; some ablation directions changed in the replay.
Five datasets were independently acquired; Elliptic and DGraph require
authorized manual acquisition. See the [verification status](docs/reproduction.md#verification-status)
for scope and limitations. Feedback and extensions are welcome through
[GitHub Issues](https://github.com/ziyao-lin/KU-GAD/issues).

## Citation

If you find KU-GAD useful in your research, please cite:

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

See [LICENSE](LICENSE) for the code license. Third-party datasets remain subject to their own terms.
