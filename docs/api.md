# Using and extending KU-GAD

[Home](../README.md) · [Reproduction](reproduction.md) · [Datasets](datasets.md)

The core components accept NumPy arrays, SciPy sparse graphs and PyTorch modules. Your own graph does not need to follow the benchmark file format.

## Use your own graph

Provide a float32 feature matrix of shape `(num_nodes, num_features)`, a sparse adjacency of shape `(num_nodes, num_nodes)`, and unique integer indices of verified normal nodes.

This example builds a small synthetic graph and scores the remaining nodes without using anomaly labels.

```python
import numpy as np
from scipy import sparse

from kugad import build_hop_tokens, build_model, train_model

rng = np.random.default_rng(0)
n = 40
features = rng.normal(size=(n, 5)).astype(np.float32)
adjacency = sparse.csr_matrix(
    (np.ones(n), (np.arange(n), np.roll(np.arange(n), 1))),
    shape=(n, n),
)
known_normal_indices = np.arange(8, dtype=np.int64)
unlabeled_indices = np.setdiff1d(np.arange(n), known_normal_indices)

tokens = build_hop_tokens(
    features, adjacency, known_normal_indices, max_hop=2
)
model = build_model(
    features.shape[1], tokens.shape[1], projector_dim=32, seed=0
)
scores, info = train_model(
    model, tokens, known_normal_indices, unlabeled_indices,
    training_seed=0, steps=2, batch_size=8, device="cpu",
)
print(list(zip(unlabeled_indices[:5], scores[:5])))
```

Scores follow the order of the supplied unlabeled indices; larger logits indicate a stronger unlabeled-like (anomaly) ranking. They are not calibrated anomaly probabilities. Select hop depth and training budget with the membership-only procedure or a justified fixed configuration. If outcome labels are available for evaluation, call `evaluate_scores` after scoring.

## Where to extend

| Module | Responsibility |
|:--|:--|
| [calibration.py](../kugad/calibration.py) | Normal-reference statistics, sparse propagation, multi-hop tokens |
| [model.py](../kugad/model.py) | Residual projector, hop-aware Transformer, composite model |
| [training.py](../kugad/training.py) | Balanced K/U loss, optimization and scoring |
| [metrics.py](../kugad/metrics.py) | Outcome-only evaluation |
| [data.py](../kugad/data.py) | Offline graph loading and membership construction |
| [datasets.py](../kugad/datasets.py) | Benchmark acquisition |
| [benchmark.py](../kugad/benchmark.py) | Paper configurations and train/evaluate pipeline |
| [experiments/](../kugad/experiments/) | Selection, ablations, reference bias, permutation and Oracle |
| [configs/](../configs/) | Paper hyperparameters; copy for new variants |
| [cli.py](../kugad/cli.py) | Experiment command routing |
| [reporting.py](../kugad/reporting.py) | Markdown and CSV outputs |
| [progress.py](../kugad/progress.py), [plotting.py](../kugad/plotting.py) | Optional presentation, not model logic |

`KUGAD(projector, reader)` accepts interchangeable PyTorch modules. The projector returns a hop sequence for each node and the reader returns a scalar logit per node. The default `build_model` preserves the paper initialization.

## Development checks

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic data and require no GPU or provider credentials.
