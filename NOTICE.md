# NOTICE

Copyright (c) 2026 General-Purpose AI Policy Lab.
SPDX-License-Identifier: CC-BY-4.0

The `LICENSE` file carries the full CC-BY-4.0 legal code. It covers what this
project adds: the human baseline tables under `data/`, the modifications to the
loading and fitting modules, and the notebooks under `analysis/`. Suggested
attribution:

> General-Purpose AI Policy Lab, "Rosetta Human Baselines", CC-BY-4.0,
> <https://github.com/General-Purpose-AI-Policy-Lab/rosetta-human-baselines>

No warranty of any kind is given; the material is offered as-is.

## Upstream code

`data_loader.py` and `fit.py` are modified copies of the files of the same name
in [`epoch-research/benchmark-stitching`](https://github.com/epoch-research/benchmark-stitching),
the code for *A Rosetta Stone for AI Benchmarks* ([arXiv 2512.00193](https://arxiv.org/abs/2512.00193)).

> MIT License. Copyright (c) 2025 Epoch AI.

MIT permits this redistribution under different terms, so long as the notice
above travels with the files. `fit_statistical_model` is upstream's, unchanged.
The additions are the human baselines and PRBench Finance in the loader, and the
PCA / multidimensional helpers in `fit.py`.

## Benchmark scores

| Source | Terms |
|---|---|
| Epoch AI benchmark data, via the clone's `data/benchmarks_runs.csv` and `data/external_benchmark_*.csv` | **CC-BY** (Epoch AI), attribution required |
| [PRBench Finance](https://scale.com/leaderboard/prbench-finance), in `data/external_benchmark_prbenchfinance.csv` | **No open license.** Scale AI Terms of Service applies. Aggregated as research with attribution; confirm terms at <https://scale.com/legal/terms> before redistributing |

The Epoch Capabilities Index this work anchors is Epoch AI's: <https://epoch.ai/eci>.

## Human baselines

Every baseline row in `data/human_*.csv` carries its own `source` (a paper, a
leaderboard or an Epoch AI page) and a `note` describing who was tested. The
scores belong to the studies that collected them and are reproduced here as
quantitative data points under the terms of those publications. Republishing a
figure that uses them means crediting those studies, not only this repository.

Blank `source` marks a **filler** row: not a measurement, an assumption. Those
rows exist only to simulate uniform coverage across difficulty levels (see the
README) and must not be quoted as human performance data.

The reporting checklist referenced in the README and in the post is Wei et al.,
*Position: Human Baselines in Model Evaluations Need Rigor and Transparency*,
ICML 2025 ([arXiv 2506.13776](https://arxiv.org/abs/2506.13776)).

## Attribution when citing

> Human expertise baselines on the Rosetta Stone capability scale, by the
> General-Purpose AI Policy Lab (CC-BY-4.0), built on `benchmark-stitching`
> (MIT, Epoch AI) over benchmark scores from Epoch AI (CC-BY) and Scale AI,
> with human baselines attributed per row.
