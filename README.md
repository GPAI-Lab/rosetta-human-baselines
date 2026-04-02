# Multi-axis-Rosetta
Extending the Rosetta framework with multiple axis of difficulty, building on the Epoch project: https://github.com/epoch-research/benchmark-stitching<br />
This repository contains the updates modules and new analysis.<br />

# Repository Structure
- **fit.py**: Core model fitting module. Modified to add PCA functionality alongside the existing 1D IRT optimizer.<br />
- **data_loader.py**: Data ingestion pipeline. Loads internal (Epoch) and external benchmark data, integrates PRBench Finance, adds human baselines as pseudo-models, and applies filtering thresholds (to let human baselines through).<br />

## Data Files
- **human_runs.csv**: Human baselines used by data_loader.py (default configuration)<br />
- **human_runs_technical.csv**: Scientific and technical human baselines only<br />
- **human_all_runs.csv**: All human baselines (all groups)<br />
- **human_all_runs_with_fillers.csv**: All human baselines + synthetic scores (score = 1 for expert groups when Average Human > 0.8)<br />
- **model_versions.csv**: Canonical model ID registry, modified to include human groups alongside AI models<br />
- **external_benchmark_prbenchfinance.csv**: Model scores for the PRBench Finance benchmark<br />
- **benchmark_optim.csv**: Benchmark optimization metadata, with PRBench Finance added<br />

## Analysis Notebooks
- **pca_emerging_capabilities.ipynb**: Principal Component Analysis<br />
- **ppca_emerging_capabilities.ipynb**: Probabilistic PCA<br />
- **ppca_multiaxis_rosetta.ipynb:** PPCA visualization (extends model_fit Figure 1)<br />
- **mirt_emerging_capabilities.ipynb**: Exploratory Multidimensional IRT<br />
- **bifactor_mirt.ipynb**: Bifactor MIRT with Schmid-Leiman transformation<br />



