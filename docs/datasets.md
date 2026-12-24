# Datasets

[Home](../README.md) · [Reproduction](reproduction.md) · [Python API](api.md)

KU-GAD does not redistribute third-party graph data. Obtain data from the listed
providers and follow their terms; code licensing does not confer data rights.
Review the terms before initiating downloads, including automatic acquisition.

## Get started

```bash
python main.py --dataset tolokers --prepare-only
python main.py --dataset tolokers --device cuda:0
```

The first command acquires and inspects the benchmark without training.
Amazon, Photo, T-Finance, Tolokers and Questions are acquired from public
research distributions when absent. Local files in `dataset/` are reused;
the loader checks the graph fields, dimensions and membership structure.
New downloads are checked for size and format before being installed. Local
files with a different size are allowed with a warning: the same graph may
be serialized differently, and matching dimensions alone do not establish
the exact paper input. Existing files are never automatically overwritten.

Elliptic and DGraph remain manual. For a shared data directory,
`--data-root /path/to/root` points to the parent of `dataset/`.

## Benchmark sources

Use the named distributions to compare against the paper. In particular,
do not replace the SVD8 graphs with different raw versions.

| Dataset | Upstream source / benchmark distributor | Source file | Local filename | Nodes | Adjacency nnz | Features |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Amazon | [CARE-GNN](https://github.com/YingtongDou/CARE-GNN), [GGAD](https://github.com/mala-lab/GGAD) | [Amazon MAT](https://drive.google.com/file/d/1V0BObRFPsR7aNa9mO7pW0I7EBOIKW2Zv/view) | `Amazon.mat` | 11,944 | 8,796,784 | 25 |
| Photo | [Amazon co-purchase source](https://github.com/shchur/gnn-benchmark), [RHO](https://github.com/mala-lab/RHO), [GGAD](https://github.com/mala-lab/GGAD) | [Photo MAT](https://drive.google.com/file/d/1FYukz12GSjNwVonCIDbKiuQH8x32WdZD/view) | `photo.mat` | 7,535 | 238,163 | 745 |
| Elliptic | [Elliptic original](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), [RHO](https://github.com/mala-lab/RHO) | [Identified historical derivative](https://drive.google.com/file/d/1XB-MoxmxtDj4OjwEp2UPBD4CIEHn_NFO/view); confirm permission before using the derivative | `elliptic.mat` | 46,564 | 73,248 | 93 |
| T-Finance | [BWGNN](https://github.com/squareRoot3/Rethinking-Anomaly-Detection), [GGAD](https://github.com/mala-lab/GGAD) | [T-Finance MAT](https://drive.google.com/file/d/1gp-KrKcxYVUEQtQy_LpPN6kJv8aiGSp6/view) | `t_finance.mat` | 39,357 | 42,445,086 | 10 |
| Tolokers | [Toloka](https://github.com/Toloka/TolokerGraph), [heterophily benchmarks](https://github.com/yandex-research/heterophilous-graphs), [AnomalyGFM](https://github.com/mala-lab/AnomalyGFM) | [tolokers_svd.mat](https://drive.google.com/file/d/1X_3qm4JC0cODHRK5gDAKdqidqQbHKDW4/view) | `tolokers.mat` | 11,758 | 530,758 | 8 |
| Questions | [Yandex heterophily benchmarks](https://github.com/yandex-research/heterophilous-graphs), [AnomalyGFM](https://github.com/mala-lab/AnomalyGFM) | [questions_svd.mat](https://drive.google.com/file/d/1AkTbn7iCTt7giy6YWoHApWRcoqZSowpE/view) | `questions.mat` | 48,921 | 202,461 | 8 |
| DGraph | [DGraph-Fin official site](https://dgraph.xinye.com/dataset) | Original DGraph-Fin (not DGraph-Fin2), obtained by following official access instructions | `dgraphfin.npz` | 3,700,550 | 4,300,999 | 17 |


## Dataset terms

| Dataset | Terms and attribution |
| --- | --- |
| Amazon | CARE-GNN and GGAD document the data acquisition. CARE-GNN's repository has an Apache-2.0 software license; separate data redistribution rights were not established. Cite CARE-GNN and the benchmark distributor. |
| Photo | Cite the original co-purchase benchmark and the RHO/GGAD distributor. The exact construction of the anomaly-labeled MAT from the original graph is not established; separate data redistribution rights were not established. |
| Elliptic | The original Kaggle data is reported as [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) ([independent published discussion](https://www.sciencedirect.com/science/article/pii/S2666281726000818)); confirm the current data card with the provider. Confirm the current terms and separate derivative permission with the rights holder before relying on a processed MAT. Do not redistribute the derivative. Cite Weber et al. (2019) and the benchmark distributor. |
| T-Finance | BWGNN provides the source dataset. GGAD distributes the matched historical graph. Separate dataset redistribution terms were not established. Cite BWGNN and GGAD. |
| Tolokers | The [original TolokerGraph dataset](https://doi.org/10.5281/zenodo.7620795) explicitly uses CC BY 4.0. Cite Likhobaba et al. (2023), Platonov et al. (2023), and AnomalyGFM. The exact aligned MAT is a later distribution; its separate redistribution terms were not established. |
| Questions | Yandex Research provides the original graph; its repository's MIT license refers to software and documentation. Separate data-specific terms for the raw graph and aligned MAT were not established. Cite Platonov et al. (2023) and AnomalyGFM. |
| DGraph | The [official terms](https://dgraph.xinye.com/clause) restrict use to non-commercial research/education and require research associates to agree before shared access. GGAD and RHO direct users to the data owner. Do not mirror or bypass access controls; cite Huang et al. (2022). |


A public download link does not establish redistribution rights. If terms
are unavailable, conflicting or do not permit your intended use, contact
the provider. Keep all third-party data out of Git.

## Feature alignment and loader

Tolokers and Questions use the eight-dimensional feature-aligned MAT files
distributed by [AnomalyGFM](https://github.com/mala-lab/AnomalyGFM). The original
Yandex benchmarks have 10 and 301 features, respectively
([Platonov et al., 2023](https://arxiv.org/abs/2302.11640)). The alignment uses
uncentered truncated SVD: for X = U S V^T, retain the first eight columns
of U multiplied by the corresponding singular values. See the
[upstream alignment script](https://github.com/mala-lab/AnomalyGFM/blob/main/svd_feature_trans.py).
We recommend the published MAT distributions instead of reconstructing them:
exact raw-to-MAT reconstruction of Questions remains unverified.

The MAT loader accepts `Network` or `A`, `Attributes` or `X`, and
`Label` or `gnd` (binary 0/1). Optional `KnownMask` restricts the candidate
pool. Amazon, Elliptic and T-Finance use row-sum normalization; the other
MAT graphs retain their raw features. The adjacency is not automatically
symmetrized and its stored self-loops are preserved.

DGraph-Fin NPZ contains `x`, `y` and `edge_index` ([E,2] or [2,E]).
The loader preserves direction, collapses duplicate edges, and maps
background labels to -1. Background nodes remain in the graph and U but
do not enter candidate sampling or outcome metrics. Official masks are
not used for candidate sampling in this protocol.

## Manual acquisition

### DGraph-Fin

1. Visit the [official data page](https://dgraph.xinye.com/dataset) and
   select the original **DGraph-Fin**, not DGraph-Fin2.
2. Review the [official terms](https://dgraph.xinye.com/clause) and follow
   any required registration/download instructions. The data are intended
   for non-commercial research and education; research associates must
   agree before shared access.
3. Extract the original `DGraphFin.zip` locally. Place the inner
   `dgraphfin.npz` in `dataset/`. Older `dataset/DGraphFin/raw/` layouts work too.
4. Inspect the graph with `python main.py --dataset dgraph --prepare-only`.
   The paper input has 3,700,550 nodes, 4,300,999 adjacency entries and 17 features.

Independent acquisition from the official provider and the archive's
byte identity with the paper input have not been verified. If acquisition fails, contact
DGraph@xinye.com; do not use unofficial mirrors.

### Elliptic

Review the original Kaggle terms, then confirm permission for the processed MAT
derivative identified in the source table before acquiring it. Independent
external acquisition of that derivative has not been verified. The raw CSV
files cannot be substituted directly for the paper MAT. If authorized,
place `elliptic.mat` in `dataset/` and run
`python main.py --dataset elliptic --prepare-only`.

## Troubleshooting

- Missing files: the command prints provider instructions and the local path.
- Unreadable files: move them aside only after inspection; they are never
  silently overwritten.
- Different dimensions or size: check the named source. An alternative
  graph may be usable but results are not directly comparable to the
  paper without further validation.
