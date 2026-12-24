# Reproducing KU-GAD

[Home](../README.md) · [Datasets](datasets.md) · [Python API](api.md)

This guide follows the published [paper](https://arxiv.org/abs/2612.36355).
Start with the experiment index, then choose a dataset and run the matching
command. No internal infrastructure, experiment tracker, or historical server
is needed for the published commands. The validation below describes observed
benchmark coverage and limits on numerical agreement.

## 1. Install and check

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
python main.py --dataset synthetic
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

The synthetic example needs no GPU, no dataset download, and no anomaly
labels during fitting. It produces a report, not a paper benchmark. Here is
the metric portion of a successful CPU seed-0 run:

```text
KU-GAD | synthetic | main | cpu
| Variant | AUROC | AUPRC |
| --- | --- | --- |
| demo | 0.544118 | 0.329296 |
Results saved to results/.../report.md
```

The exact path and display may vary by run. For
real experiments use `--device cuda:0` on a compatible GPU; CPU is the safe
default. The approximate scale (not a fixed runtime promise) is one seed
for a diagnostic, five for a paper run, many hundreds of trajectories for
selection and Oracle. DGraph's millions of nodes require especially large
memory; check your hardware before running it.

## 2. Get the data

```bash
python main.py --dataset photo --prepare-only
```

Supported dataset identifiers: `amazon`, `photo`, `elliptic`,
`t_finance`, `tolokers`, `questions`, `dgraph`.
The first use of a public research distribution automatically caches its
file in `dataset/`. Elliptic and DGraph require manual acquisition; follow
the [data guide](datasets.md) and provider conditions. A correct shape
matches the table profile, not necessarily the exact historical bytes.

## 3. Paper-to-code index

Read the row for the specific paper item, then use the corresponding recipe.
The dataset sets below match the published items, not every possible
combination supported by the runner.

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

Figure 1 describes the method; the [Python API](api.md) shows how to use
its components on a custom graph. Table 1's competing baseline results
are from cited papers, not reimplemented here.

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

Use the same command with each of the seven identifiers, after checking
data permissions. For the first four datasets, model/training seeds are
zero while split seeds vary; the remaining three share seed across all axes.
The 15% budget is the candidate-prefix rate, not the rate of verified normals.
DGraph preserves background nodes in training and excludes them from metrics.
Profiles in `configs/` are fixed; do not edit them to chase reported metrics.

### Validation and custom profiles

The published profiles were run on all seven graphs. Five input files were
independently obtained and matched to the historical bytes. The Elliptic and
DGraph runs used authorized existing files. Follow the
[manual acquisition instructions](datasets.md#manual-acquisition) for those
two graphs. Independent external acquisition of both manual datasets and
byte identity of the official DGraph archive remain unverified.

The fixed-profile replay yielded close main-table means overall, with
larger differences on individual splits. For example, the Elliptic mean
AUPRC was 78.31% in the replay and 76.91% in the paper. Some controlled
comparisons also changed direction. Elliptic without CLS changed direction
for AUROC and AUPRC, Elliptic without hop embeddings changed direction for
AUPRC, and T-Finance hop-only changed direction for AUROC. A controlled
comparison of the original and release implementations under the same runtime produced identical scores on the tested Photo split, while
changing the runtime with fixed source produced differences before the first
parameter update. This does not identify the responsible library or explain
every dataset's deviation. The replay used PyTorch 2.4.1 on Linux CPU and CUDA, including RTX 2080 Ti and RTX 4090.
Matching input bytes and protocol does not guarantee exact numerical replay
across software builds and devices.

The membership-only selector was rerun with five folds per development
split, choosing hop depth before checkpoint. It returned the same pair as
the published profile for T-Finance and DGraph. Five full fits per changed
profile yielded the following results. These are paired evaluations on
the same benchmark splits used for selection, with no anomaly outcome used
to choose the profiles.

| Dataset | Selected H / updates | AUROC (%) | Trapezoidal AUPRC (%) | AUPRC change vs. fixed replay (pp) |
| --- | ---: | ---: | ---: | ---: |
| Amazon | 10 / 32 | 89.84 | 72.15 | −2.24 |
| Photo | 10 / 32 | 94.72 | 81.09 | +0.70 |
| Elliptic | 0 / 2048 | 91.17 | 76.85 | −1.47 |
| Tolokers | 7 / 32 | 73.75 | 43.68 | +0.00 |
| Questions | 12 / 128 | 57.93 | 5.74 | +0.23 |

AUPRC fell on all five Amazon splits. Photo's mean improved while its
largest split-level decline was 6.27 percentage points. These results
measure sensitivity to configuration within the benchmark protocol.
Independent generalization and uniform gains remain unestablished.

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
`--permutation-index 0` selects one permutation for a diagnostic only.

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
noise, all-equal seed axes. This deliberately uses normal outcomes to form
controlled reference pools, not for model fitting. The figure uses the
difference in mean AUROC from beta=0. Run all variants to obtain the curve.

![Paper Figure 2: reference bias versus change in AUROC.](../assets/reference-bias.png)

*Published Figure 2, not an output of a new replay.*

### Reference budget (Figure 3)

```bash
python main.py --dataset photo --experiment budget --device cuda:0 --out results/budget-photo
```

Variants: `1`, `5`, `10`, `15`. These are nested candidate-prefix budgets,
not guaranteed normal fractions; score native U and evaluate identical
native U15. The figure uses five-seed mean and sample SD.

![Paper Figure 3: reference budget versus AUROC and AUPRC.](../assets/reference-budget.png)

*Published Figure 3, not an output of a new replay.*

For either sensitivity study repeat on the six shared datasets. Plot one
completed run or combine several datasets, without rerunning training:

```bash
python -m pip install -e ".[plot]" -c requirements.txt
python main.py --plot-from results/budget-photo --out results/budget-figure
```

Pass multiple completed result directories from the same or both sensitivity
studies to `--plot-from`. The plotting command consumes `figure.csv`; it
does not reproduce the original styling exactly. Partial or diagnostic
curves are labeled accordingly.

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
complete U for Full-U. Table 8 uses step-wise AP, not trapezoidal AUPRC.
This is an outcome-aware scientific control, not a deployable detector.

### Configuration selection (Appendix D)

```bash
python main.py --dataset photo --experiment selector --device cuda:0 --out results/photo-selector
```

By default both stages run: select H=0–20, then select a checkpoint with
one continuous trajectory at the chosen H. Five seeds and five membership
folds are mandatory. Use `--stage hop` for depth only, or
`--stage checkpoint --max-hop 7` to explicitly fix the depth (without
`--max-hop`, checkpoint-only uses the published depth).

Calibrate using K-fit alone. Selection uses held-out membership AUC,
not an anomaly outcome. Compare selected H/steps and membership AUC with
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
| `result.json` | Full structured result, including Oracle audits; add `--json` |

Read `report.md` first, then compare `summary.csv` with the paper:
`auroc_mean` and `auprc_trapezoidal_mean` for Tables 1–7, and
`ap_mean` for Table 8. For example, 0.8059 corresponds to 80.59%.
SD fields are sample standard deviations, blank for one split. In Oracle
reports distinguish layer, population and dose; in permuted-graph reports
the per-permutation rows are not independent split seeds. Do not confuse
`paper_config_match` (main profile) with exact data identity or successful
numerical reproduction. Ablation interventions deliberately change the
main profile.

Interactive terminals show nested progress bars (split/arm/fold and optimizer
steps); use `--no-progress` for quiet output or `--progress` to force bars in
a noninteractive session. The display never evaluates anomaly outcomes for
training. Longer experiments write the completed report at the end; an
interrupted run is not a completed experiment and automatic resume is not
implemented. Run different datasets into separate result directories.

For a cheap end-to-end diagnostic (not a paper number):

```bash
python main.py --dataset photo --experiment ablation --variant no-propagation --seed 0 --steps 1 --device cpu --out results/photo-smoke
```

For a research variant, copy a profile from `configs/` and pass
`--config path/to/custom.json` to the main experiment. Do not retune against
test anomaly labels. See [Python API](api.md) to replace components.

## Oracle protocol details

The oracle is excluded from KU-GAD's label-free claim. It has its own
four-dataset profiles:

| Dataset | H | Optimizer steps | Batch | Reader LR | Projector LR scale |
|---|---:|---:|---:|---:|---:|
| Amazon | 0 | 36 | 8192 | 0.0003 | 1 |
| Photo | 11 | 32 | 8192 | 0.001 | 0.01 |
| Elliptic | 0 | 2520 | 1024 | 0.0001 | 1 |
| T-Finance | 20 | 120 | 4096 | 0.001 | 1 |

All use model/training seed 0, dimension 32 and AdamW decay 0.0001.
Outer U folds use the original SHA-256 ordering. A few historical namespace
strings in the permutation and Oracle seeds are intentional: changing them
would change the actual experiment. K calibrates all hops.
Each strict fold excludes its held-out outcomes from fitting. A five-fold
label-free C0 source is regenerated before weighting; the original frozen
C0 file bytes are not bundled or independently matched. The score-conditioned
shuffle uses that joined OOF source, as in the original protocol (other folds'
models can use the held-out node's **membership**, not its outcome).
Fixed reader flattens Q_H divided by sqrt(H+1), uses a zero-initialized
L-BFGS-B logistic objective with L2=0.001; neural interventions preserve
initialization, draws, K loss and population-mean-one U weights without
batch renormalization. The strict five-fold pooled scores are evaluated on
the intersection of U across all five split seeds, even when one seed is
requested. Full-U intentionally trains and scores on the same U, including
outcome-derived weighting. Step-wise AP is explicitly separate from main
trapezoidal AUPRC. The difficulty proxy is a fold-local oracle
linear reader; it is for post-fit analysis only.

By default the runner includes all 19 strict arms and seven Full-U arms,
plus five strict C0 and five proxy fits per split. Across four datasets and
five seeds this corresponds to 4,040 trajectories (3,940 original new fits
plus 100 formerly adopted frozen C0 trajectories). Use `--oracle-aligned-only`
for Table 8 only. `--steps` changes only neural diagnostic steps, not the
convex solver's historical convergence settings. No outcome-aware output is
an estimate of deployable anomaly detection performance.

## Verification status

- Real-data execution covered the seven main benchmarks and selectors, the
  six supporting ablation and sensitivity graphs, and all four aligned
  Oracle graphs. This verifies coverage of the implemented protocol.
  Numerical agreement to the precision reported in the paper varies.
- Original frozen Oracle baseline scores are not included; the runner
  regenerates them via the paper's five-fold label-free baseline. Full-U
  Oracle deliberately uses outcome information and cannot support the
  ordinary detector's label-free claim.
- The two last-digit discrepancies in historical summaries are Photo
  simple-mean AUROC (0.922491... versus 0.923 in the paper) and T-Finance
  hop-only AUPRC (0.723457... versus 0.724). Do not adjust results to match
  rounded paper numbers.
- Dataset dimensions and file format are checked; they do not prove byte
  identity. Five independently acquired public distributions matched the paper
  inputs. Elliptic and DGraph were run using authorized existing files;
  external acquisition of those two inputs and the identity of DGraph's
  official archive remain unverified. See [datasets](datasets.md).
- The package implements KU-GAD, not the competing baseline code or the
  original figure-rendering scripts. The optional plotting command renders
  the saved numerical curve inputs, not an exact copy of the original style.
