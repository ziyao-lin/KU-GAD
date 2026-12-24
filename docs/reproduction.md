# KU-GAD Reproduction Guide

[Home](../README.md) · [Datasets](datasets.md) · [Extend KU-GAD](#extending-ku-gad)

Follow the [experiment index](#3-paper-to-code-index) to find commands for
the [paper](https://arxiv.org/abs/2612.36355). The workflow covers environment setup,
data preparation, experiment execution, output formats and [reproduction notes](#reproduction-notes).

<a id="1-install-and-check"></a>

## 1. Set up the environment

The [quick start](../README.md#quick-start) uses Conda and
[environment.yml](../environment.yml), which installs Python 3.12 and the
dependencies pinned in [requirements.txt](../requirements.txt). Run it
from the repository root. It uses the default PyTorch wheel for your
platform; on Linux, that wheel may download substantial CUDA dependencies
even for CPU use.

For a smaller Linux CPU installation or explicit CUDA wheel selection, use
a fresh environment and install PyTorch first. Without Conda, the tested
Linux CPU setup is:

```bash
git clone https://github.com/ziyao-lin/KU-GAD.git
cd KU-GAD
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c requirements.txt
python main.py --dataset photo --seed 0
```

For GPU or a different OS, choose the PyTorch 2.4.1 wheel that matches your
platform and driver from the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/),
then execute the remaining installation commands. The same wheel-first
approach works in a fresh Conda environment created with
`conda create -n kugad python=3.12 pip -y` and
`conda activate kugad`, instead of the venv setup commands.
On Windows PowerShell,
activate with `.venv\Scripts\Activate.ps1`. Check the installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

The Photo example runs a real paper split on CPU and automatically acquires
the benchmark from its distributor. It writes a Markdown report and CSVs.
For an offline smoke test with a generated graph, use
`python main.py --dataset synthetic`.

Use `--device cuda:0` for GPU experiments. A paper benchmark uses five
splits; configuration selection and Oracle studies involve many more fits.
DGraph has millions of nodes and requires additional memory.

## 2. Get the data

```bash
python main.py --dataset photo --prepare-only
```

Supported dataset identifiers: `amazon`, `photo`, `elliptic`,
`t_finance`, `tolokers`, `questions`, `dgraph`.
The first use of a public research distribution automatically caches its
file in `dataset/`. Elliptic and DGraph require manual acquisition; follow
the [data guide](datasets.md) for sources, permissions and format details.

## 3. Paper-to-code index

Select a paper item and follow its recipe for the listed datasets.

| Paper item | Dataset scope | Command / recipe |
|---|---|---|
| Table 1 — main results | All seven | [Main results](#main-results-table-1) |
| Table 2 — controlled ablation | Amazon, Photo, T-Finance, Tolokers | [Main ablations](#main-ablations-tables-2-and-4) |
| Table 3 — graph profiles | All seven | [Get the data](#2-get-the-data), `--prepare-only` |
| Table 4 — complete ablation | Six (except DGraph) | [Main ablations](#main-ablations-tables-2-and-4) |
| Table 5 — calibration | Photo, T-Finance, Tolokers | [Calibration](#calibration-table-5) |
| Table 6 — reader | Six (except DGraph) | [Reader](#reader-table-6) |
| Table 7 / Figure 2 — reference bias | Six (except DGraph) | [Reference bias](#reference-bias-table-7-and-figure-2) |
| Figure 3 — reference budget | Six (except DGraph) | [Reference budget](#reference-budget-figure-3) |
| Table 8 — Oracle | Amazon, Photo, Elliptic, T-Finance | [Oracle](#oracle-table-8) |
| Appendix D — label-free configuration | All seven | [Configuration selection](#configuration-selection-appendix-d) |

Figure 1 describes the method; [Extending KU-GAD](#extending-ku-gad) covers
using its components on a custom graph. This repository implements KU-GAD;
Table 1's competing baseline results come from the cited papers.

### Main results (Table 1)

```bash
python main.py --dataset photo --device cuda:0 --out results/photo-main
```

The default is five paper splits (seeds 0–4). To check a single split:

```bash
python main.py --dataset photo --seed 0 --device cuda:0 --out results/photo-seed0
```

Published Table 1 means (fractions)

| Dataset | AUROC | AUPRC (trapezoidal) |
|---|---:|---:|
| Amazon | 0.9046 | 0.7393 |
| Photo | 0.9492 | 0.8059 |
| Elliptic | 0.9068 | 0.7691 |
| T-Finance | 0.8901 | 0.7100 |
| Tolokers | 0.7345 | 0.4354 |
| Questions | 0.5843 | 0.0545 |
| DGraph | 0.7477 | 0.0341 |

Use the same command with each of the seven dataset identifiers listed above.
For the first four datasets, model/training seeds are zero while split seeds
vary; the remaining three share a seed across all axes.
The 15% budget specifies the candidate-prefix rate; the verified-normal
fraction depends on the sampled candidates. DGraph retains background nodes
during training and excludes them from metrics. The paper profiles live in
`configs/`.

### Custom profiles

To try your own profile, copy the corresponding file from `configs/`,
edit the copy, and pass it explicitly. The default command still uses the
published profile.

```bash
cp configs/photo.json photo-custom.json
# Edit photo-custom.json to specify your intended settings.
python main.py --dataset photo --config photo-custom.json --seed 0 --device cuda:0 --out results/photo-custom --json
```

### Main ablations (Tables 2 and 4)

```bash
python main.py --dataset photo --experiment ablation --device cuda:0 --out results/photo-ablation
```

Omit `--variant` for all arms. Select an individual paper row as follows:

| Paper row | `--variant` |
|---|---|
| Full KU-GAD | `full` |
| No calibration | `no-calibration` |
| No propagation (H=0) | `no-propagation` |
| Permuted graph | `permuted-graph` |
| Terminal hop only | `terminal-hop` |
| Simple aggregation | `simple-aggregation` |

Example: Photo with no propagation.

```bash
python main.py --dataset photo --experiment ablation --variant no-propagation --device cuda:0 --out results/photo-h0
```

Compare its five-seed AUROC/AUPRC with Table 4's 0.672/0.189.
Permuted graph averages five independent permutations within each split,
then averages the five splits; Elliptic H=0 has no such row.
Use `--permutation-index 0` to inspect a single permutation.

### Calibration (Table 5)

```bash
python main.py --dataset photo --experiment calibration --device cuda:0 --out results/photo-calibration
```

Repeat for `t_finance` and `tolokers`. Variants: `full`, `input-only`,
`hop-only`, `no-calibration`. Hop calibration affects nonzero-hop responses;
q0 remains R0. For Photo, the paper full and input-only rows report
0.949/0.806 and 0.941/0.759, respectively.

### Reader (Table 6)

```bash
python main.py --dataset photo --experiment reader --device cuda:0 --out results/photo-reader
```

Variants: `full`, `no-cls` (mean pool encoded tokens), `no-hop-embedding`.
Repeat for the six shared-protocol graphs. Compare mean and sample SD in
`summary.csv` with Table 6, not only the mean.

### Reference bias (Table 7 and Figure 2)

```bash
python main.py --dataset photo --experiment reference-bias --device cuda:0 --out results/bias-photo
```

Variants: `0`, `0.5`, `1`, `2`, `4`. Normal-only raw-feature PC1,
20% normal evaluation holdout plus all anomalies, Gumbel top-k with shared
noise, all-equal seed axes. The reference-bias experiment uses normal outcomes
to construct controlled reference pools; fitting uses K/U membership. The figure uses the
difference in mean AUROC from beta=0. Run all variants to obtain the curve.

![Paper Figure 2: reference bias versus change in AUROC.](../assets/reference-bias.png)

*Figure 2 from the paper.*

### Reference budget (Figure 3)

```bash
python main.py --dataset photo --experiment budget --device cuda:0 --out results/budget-photo
```

Variants: `1`, `5`, `10`, `15`. The nested candidate-prefix budgets yield
different verified-normal fractions. Score native U and evaluate on the common
U15 population. The figure uses five-seed mean and sample SD.

![Paper Figure 3: reference budget versus AUROC and AUPRC.](../assets/reference-budget.png)

*Figure 3 from the paper.*

For either sensitivity study, repeat on the six shared datasets. Plot
saved curves from one or several datasets:

```bash
python -m pip install -e ".[plot]" -c requirements.txt
python main.py --plot-from results/budget-photo --out results/budget-figure
```

Pass multiple completed result directories to `--plot-from`. It renders
`figure.csv` using the repository's plotting style, with scope labels for
partial runs.

### Oracle (Table 8)

For CUDA, set the cuBLAS workspace before Python starts. The Oracle's
deterministic fixed reader uses cuBLAS after its neural baseline has
already initialized CUDA.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python main.py --dataset amazon --experiment oracle --oracle-aligned-only --device cuda:0 --out results/amazon-oracle --json
```

In PowerShell set `$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'` before
running the same Python command. This setting is only needed for the
CUDA recipe.

Repeat for Photo, Elliptic, and T-Finance. All three layers run by default;
`--variant fixed-reader`, `end-to-end`, or `full-u` selects a layer. The
aligned-only flag selects Table 8 arms; omitting it includes strict shuffle
controls. Use the strict U_cross population for fixed-reader/end-to-end and
complete U for Full-U. Table 8 reports step-wise AP. Oracle is an outcome-aware
scientific control for analyzing the detector.

### Configuration selection (Appendix D)

```bash
python main.py --dataset photo --experiment selector --device cuda:0 --out results/photo-selector
```

By default both stages run: select H=0–20, then select a checkpoint with
one continuous trajectory at the chosen H. Five seeds and five membership
folds are mandatory. Use `--stage hop` for depth only, or
`--stage checkpoint --max-hop 7` to explicitly fix the depth (without
`--max-hop`, checkpoint-only uses the published depth).

Calibrate using K-fit alone and select configurations by held-out K/U
membership AUC. Compare selected H/steps and membership AUC with
Appendix D; Photo's selected H/steps are 7/32, proxy AUCs approximately
0.550/0.554. Full selection is computationally expensive.

## 4. Reading your results

Each run writes a new directory (automatic name under `results/` by
default). Explicit `--out` is a directory that must not already exist.

| File | Purpose |
|---|---|
| `report.md` | Human-readable settings, warnings and metrics |
| `summary.csv` | Variant means and sample SD (benchmark/diagnostic experiments) |
| `runs.csv` | Per-split/arm metrics and model configuration |
| `selection.csv`, `folds.csv` | Candidate means and per-fold membership AUC for the selector |
| `dataset.csv` | Data shape and split counts for preparation |
| `figure.csv` | Numerical sensitivity curve data when available |
| `result.json` | Detailed structured results, including Oracle controls; add `--json` |

Read `report.md` first, then compare `summary.csv` with the paper:
`auroc_mean` and `auprc_trapezoidal_mean` for Tables 1–7, and
`ap_mean` for Table 8. For example, 0.8059 corresponds to 80.59%.
SD fields are sample standard deviations, blank for one split. In Oracle
reports, compare the same layer, population and dose. Permuted-graph rows
group multiple permutations within each split seed. The `paper_config_match`
field indicates whether the main experiment uses the published configuration;
ablation arms use their corresponding interventions.

Interactive terminals show nested progress bars (split/arm/fold and optimizer
steps); use `--no-progress` for quiet output or `--progress` to force bars in
a noninteractive session. Completed reports are written at the end of each
run. Restart interrupted runs in a new output directory. Use a separate
result directory for each dataset.

For a quick end-to-end smoke test:

```bash
python main.py --dataset photo --experiment ablation --variant no-propagation --seed 0 --steps 1 --device cpu --out results/photo-smoke
```

For a research variant, copy a profile from `configs/` and pass
`--config path/to/custom.json` to the main experiment. Select configurations
using membership-only validation and reserve anomaly labels for evaluation.
See [Extending KU-GAD](#extending-ku-gad) to replace components.

## Extending KU-GAD

Copy a profile from [`configs/`](../configs) to change model settings, and
use [`experiments/`](../kugad/experiments) for new experimental controls.
For method changes, start with:

| Module | Role |
| --- | --- |
| [calibration.py](../kugad/calibration.py) | Normal-relative statistics, propagation and hop tokens |
| [model.py](../kugad/model.py) | Residual projector and hop-sequence Transformer |
| [training.py](../kugad/training.py) | Known–unlabeled objective and optimization |

The same components work with a custom NumPy float32 feature matrix `x`,
SciPy sparse adjacency `adjacency`, verified-normal index array `known`
and its unlabeled complement `unlabeled`:

```python
from kugad import build_hop_tokens, build_model, train_model

tokens = build_hop_tokens(x, adjacency, known, max_hop=2)
model = build_model(x.shape[1], tokens.shape[1], projector_dim=32, seed=0)
scores, info = train_model(
    model, tokens, known, unlabeled,
    training_seed=0, steps=32, batch_size=4096, device="cpu",
)
```

Scores follow the supplied unlabeled indices; larger logits indicate stronger
anomaly ranking. For reproducible extensions, use membership-only selection
for hop depth and training budget, then evaluate with `evaluate_scores`.
`KUGAD(projector, reader)` accepts interchangeable PyTorch modules.

## Oracle protocol details

The outcome-aware Oracle control uses four dataset-specific profiles:

| Dataset | H | Optimizer steps | Batch | Reader LR | Projector LR scale |
|---|---:|---:|---:|---:|---:|
| Amazon | 0 | 36 | 8192 | 0.0003 | 1 |
| Photo | 11 | 32 | 8192 | 0.001 | 0.01 |
| Elliptic | 0 | 2520 | 1024 | 0.0001 | 1 |
| T-Finance | 20 | 120 | 4096 | 0.001 | 1 |

All use model/training seed 0, dimension 32 and AdamW decay 0.0001.
Outer U folds use the paper's SHA-256 ordering and seed namespaces.
K calibrates all hops. Each strict fold excludes its held-out outcomes
from fitting. A five-fold membership-only C0 source is regenerated before
weighting; the original serialized C0 scores have not been independently byte-matched.
The score-conditioned shuffle uses the joined out-of-fold source; models
from other folds can use the held-out node's membership only.
Fixed reader flattens Q_H divided by sqrt(H+1), uses a zero-initialized
L-BFGS-B logistic objective with L2=0.001; neural interventions preserve
initialization, draws, K loss and population-mean-one U weights without
batch renormalization. The strict five-fold pooled scores are evaluated on
the intersection of U across all five split seeds, even when one seed is
requested. Full-U trains and scores on the same U with outcome-derived
weighting. The Oracle reports step-wise AP; the main benchmark reports
trapezoidal AUPRC. The difficulty proxy is a fold-local Oracle linear reader
used for post-fit analysis.

By default the runner includes all 19 strict arms and seven Full-U arms,
plus five strict C0 and five proxy fits per split. Across four datasets and
five seeds this corresponds to 4,040 trajectories, including 100 regenerated
C0 trajectories. Use `--oracle-aligned-only` for Table 8. The `--steps` flag
overrides neural training steps while retaining the convex solver's settings.

<a id="verification-status"></a>

## Reproduction notes

The release was run on all seven main benchmarks and selectors, six ablation
and sensitivity graphs, and four aligned Oracle graphs using PyTorch 2.4.1
on Linux CPU and CUDA (RTX 2080 Ti and RTX 4090). Five independently acquired
public distributions matched the paper inputs byte for byte. Elliptic and
DGraph used authorized existing files; see the [manual acquisition guide](datasets.md#manual-acquisition)
for the status of independent access.

With the published profiles, the largest main-table mean difference was
Elliptic AUPRC (78.31% in the release run versus 76.91% in the paper).
Some ablation comparisons changed direction: Elliptic without CLS (both
metrics), Elliptic without hop embeddings (AUPRC), and T-Finance hop-only
(AUROC). For Photo, the original and released implementations produced
identical scores on the tested split under the same runtime; changing the
runtime with fixed source produced differences before the first parameter
update. The specific library and the source of other datasets' differences
remain unresolved. Numerical results depend on the software and hardware.

Two summary values differ at the last published digit: Photo
simple-mean AUROC (0.922491… versus 0.923) and T-Finance hop-only AUPRC
(0.723457… versus 0.724).

### Configuration-selection sensitivity

The membership-only selector returned the published hop/step pair for
T-Finance and DGraph. For the other profiles, five fits on the same
benchmark splits used for selection yielded:

| Dataset | Selected H / updates | AUROC (%) | Trapezoidal AUPRC (%) | AUPRC change vs. fixed profile (pp) |
| --- | ---: | ---: | ---: | ---: |
| Amazon | 10 / 32 | 89.84 | 72.15 | −2.24 |
| Photo | 10 / 32 | 94.72 | 81.09 | +0.70 |
| Elliptic | 0 / 2048 | 91.17 | 76.85 | −1.47 |
| Tolokers | 7 / 32 | 73.75 | 43.68 | +0.00 |
| Questions | 12 / 128 | 57.93 | 5.74 | +0.23 |

Selection uses membership labels only. Amazon AUPRC fell on each of its five
splits; Photo's largest split-level decline was 6.27 percentage points despite
an improvement in its mean. These paired results describe configuration
sensitivity on the benchmark splits. The published profiles remain the defaults.
