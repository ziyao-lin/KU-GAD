# KU-GAD

Read [README.md](README.md), [the reproduction guide](docs/reproduction.md), and [the API guide](docs/api.md).

- Keep the reusable detector independent of benchmark acquisition and experiments. Use descriptive names, ordinary Python and small PyTorch modules.
- Ordinary training and configuration selection consume K/U membership, not anomaly outcomes. Oracle controls belong exclusively in `kugad/experiments/`.
- Preserve paper configurations, seed axes, split order, calibration and metric definitions when reproducing the paper. Use separate configurations for variants.
- Obtain data from authorized sources; never commit data, predictions, credentials or local infrastructure information. See [datasets](docs/datasets.md).
- Use `main.py` for paper experiments; read the Markdown report and CSVs first. Add `--json` for full structured audits.
- Check changes with `python main.py --dataset synthetic` and `python -m unittest discover -s tests -v`. CPU tests are not full benchmark replay.
