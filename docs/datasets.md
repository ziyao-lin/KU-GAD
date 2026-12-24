# Datasets

[Home](../README.md) · [Reproduction](reproduction.md) · [Extend KU-GAD](reproduction.md#extending-ku-gad)

Obtain benchmark data from the providers below under their respective terms.
This repository distributes code only; review the dataset terms before downloading.

## Get started

```bash
python main.py --dataset tolokers --prepare-only
python main.py --dataset tolokers --device cuda:0
```

The first command acquires and inspects the benchmark without training.
Amazon, Photo, T-Finance, Tolokers and Questions are acquired from public
research distributions when absent. Local files in `dataset/` are reused;
the loader checks the graph fields, dimensions and membership structure.
New downloads are checked for size and format. Local files are reused as-is;
a size mismatch triggers a warning and may affect comparability with the paper.
Dimension checks describe graph structure; file identity requires a byte-level comparison.

Elliptic and DGraph require manual acquisition. For a shared data directory,
`--data-root /path/to/root` points to the parent of `dataset/`.

## Benchmark sources

Use the listed distributions for paper experiments, including the eight-feature
SVD versions of Tolokers and Questions.

| Dataset | Upstream source / benchmark distributor | Source file | Local filename | Nodes | Adjacency nnz | Features |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Amazon | [CARE-GNN](https://github.com/YingtongDou/CARE-GNN), [GGAD](https://github.com/mala-lab/GGAD) | [Amazon MAT](https://drive.google.com/file/d/1V0BObRFPsR7aNa9mO7pW0I7EBOIKW2Zv/view) | `Amazon.mat` | 11,944 | 8,796,784 | 25 |
| Photo | [Amazon co-purchase source](https://github.com/shchur/gnn-benchmark), [RHO](https://github.com/mala-lab/RHO), [GGAD](https://github.com/mala-lab/GGAD) | [Photo MAT](https://drive.google.com/file/d/1FYukz12GSjNwVonCIDbKiuQH8x32WdZD/view) | `photo.mat` | 7,535 | 238,163 | 745 |
| Elliptic | [Elliptic original](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), [RHO](https://github.com/mala-lab/RHO) | [Processed MAT](https://drive.google.com/file/d/1XB-MoxmxtDj4OjwEp2UPBD4CIEHn_NFO/view); confirm permission before using the derivative | `elliptic.mat` | 46,564 | 73,248 | 93 |
| T-Finance | [BWGNN](https://github.com/squareRoot3/Rethinking-Anomaly-Detection), [GGAD](https://github.com/mala-lab/GGAD) | [T-Finance MAT](https://drive.google.com/file/d/1gp-KrKcxYVUEQtQy_LpPN6kJv8aiGSp6/view) | `t_finance.mat` | 39,357 | 42,445,086 | 10 |
| Tolokers | [Toloka](https://github.com/Toloka/TolokerGraph), [heterophily benchmarks](https://github.com/yandex-research/heterophilous-graphs), [AnomalyGFM](https://github.com/mala-lab/AnomalyGFM) | [tolokers_svd.mat](https://drive.google.com/file/d/1X_3qm4JC0cODHRK5gDAKdqidqQbHKDW4/view) | `tolokers.mat` | 11,758 | 530,758 | 8 |
| Questions | [Yandex heterophily benchmarks](https://github.com/yandex-research/heterophilous-graphs), [AnomalyGFM](https://github.com/mala-lab/AnomalyGFM) | [questions_svd.mat](https://drive.google.com/file/d/1AkTbn7iCTt7giy6YWoHApWRcoqZSowpE/view) | `questions.mat` | 48,921 | 202,461 | 8 |
| DGraph | [DGraph-Fin official site](https://dgraph.xinye.com/dataset) | Original DGraph-Fin, via official access instructions | `dgraphfin.npz` | 3,700,550 | 4,300,999 | 17 |

## Dataset terms

| Dataset | Terms and attribution |
| --- | --- |
| Amazon | Cite CARE-GNN and GGAD. The CARE-GNN repository uses the Apache-2.0 software license. |
| Photo | Cite the original co-purchase benchmark and RHO/GGAD. Use the distributed anomaly-labeled MAT; its exact construction from the original graph remains undocumented here. |
| Elliptic | The original data is reported as [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) ([published discussion](https://www.sciencedirect.com/science/article/pii/S2666281726000818)). Confirm the current provider terms and permission for the processed derivative; keep the derivative local. Cite Weber et al. (2019) and the benchmark distributor. |
| T-Finance | Cite BWGNN and GGAD. |
| Tolokers | The [original TolokerGraph dataset](https://doi.org/10.5281/zenodo.7620795) uses CC BY 4.0. Cite Likhobaba et al. (2023), Platonov et al. (2023), and AnomalyGFM. The aligned MAT is a separate distribution. |
| Questions | Yandex Research's repository uses MIT for software and documentation. Cite Platonov et al. (2023) and AnomalyGFM. |
| DGraph | The [official terms](https://dgraph.xinye.com/clause) restrict use to non-commercial research/education and require research associates to agree before shared access. Use the official provider and cite Huang et al. (2022). |

Software licenses and public download links are not data redistribution licenses.
Separate redistribution rights for the MAT distributions, and data-specific terms
for the raw Questions graph, have not been established here. Contact the provider
for any additional permissions and keep third-party data out of Git.

## Feature alignment and loader

Tolokers and Questions use the eight-dimensional feature-aligned MAT files
distributed by [AnomalyGFM](https://github.com/mala-lab/AnomalyGFM). The original
Yandex benchmarks have 10 and 301 features, respectively
([Platonov et al., 2023](https://arxiv.org/abs/2302.11640)). The alignment uses
uncentered truncated SVD: for X = U S V^T, retain the first eight columns
of U multiplied by the corresponding singular values. See the
[upstream alignment script](https://github.com/mala-lab/AnomalyGFM/blob/main/svd_feature_trans.py).
Use the published MAT distributions for the paper experiments. Exact
raw-to-MAT reconstruction of Questions remains unverified.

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
   select the original **DGraph-Fin**.
2. Review the [official terms](https://dgraph.xinye.com/clause) and follow
   any required registration/download instructions. The data are intended
   for non-commercial research and education; research associates must
   agree before shared access.
3. Extract the original `DGraphFin.zip` locally. Place the inner
   `dgraphfin.npz` in `dataset/`. Older `dataset/DGraphFin/raw/` layouts work too.
4. Inspect the graph with `python main.py --dataset dgraph --prepare-only`.
   The paper input has 3,700,550 nodes, 4,300,999 adjacency entries and 17 features.

For access issues, contact the dataset provider at DGraph@xinye.com.
Independent acquisition of the official archive and its byte-level match
to the paper input remain unverified.

### Elliptic

Review the original Kaggle terms, then confirm permission for the processed MAT
derivative listed in the source table before acquiring it. Independent
acquisition of that derivative remains unverified. Use the processed MAT
rather than the raw CSV files. Once authorized, place `elliptic.mat` in
`dataset/` and run
`python main.py --dataset elliptic --prepare-only`.

## Troubleshooting

- Missing files: the command prints provider instructions and the local path.
- Unreadable files: inspect the file and move it aside before retrying.
- Different dimensions or size: check the listed distribution. Validate
  alternate graph versions before comparing metrics with the paper.
