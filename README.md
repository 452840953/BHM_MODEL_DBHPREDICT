# BHM_MODEL_DBHPREDICT

Public code and processed data for the paper:

*A dynamic Bayesian hierarchical model of individual-tree DBH growth under small-sample conditions*

This repository provides a reproducibility package for individual-tree diameter at breast height (DBH) modelling in a small-sample forestry setting. It includes the processed EB2 dataset, bundled paper-reproduction assets, figure-generation scripts, and reusable Bayesian and deterministic model code.

## What This Repository Is For

This repository supports two main use cases:

1. Reproduce the paper figures from bundled data, bundled weights, and bundled result tables.
2. Inspect and reuse the modelling code, presets, and preserved workflows for related analyses.

If you only want to rebuild the paper figures, start with `reproduce_paper.py`.

## Repository Contents

- `data/`
  - processed release data used by the public package
- `reproduction_assets/`
  - fixed assets pinned to paper-figure reproduction
- `output/`
  - bundled paper figures, result tables, weights, and derived outputs
- `model/`
  - reusable deterministic and Bayesian model definitions
- `pycode/`
  - preserved script-level workflows used in the project
- `reproduce_paper.py`
  - entry point for paper-figure reproduction
- `run_model.py`
  - entry point for configurable model families and preserved workflows

## Quick Start

Run commands from the repository root.

Create the environment with Conda:

```powershell
conda env create -f environment.yml
conda activate bayes_env
```

Or install the Python dependencies into an existing Python 3.11 environment:

```powershell
pip install -r requirements.txt
```

## Reproduce Paper Figures

The most stable public entry point is the paper-reproduction route. It reuses bundled assets and does not require retraining.

List supported figures:

```powershell
python reproduce_paper.py list
```

Check which bundled inputs and figure outputs are present:

```powershell
python reproduce_paper.py status
```

Render one figure:

```powershell
python reproduce_paper.py run --name fig7
```

Render all supported figures:

```powershell
python reproduce_paper.py run-all
```

Supported paper figures currently include `fig3b`, `fig4a`, `fig4b`, `fig5`, `fig6`, and `fig7`.

Generated figures are written under `output/figures/`.

## Reuse The Modelling Code

For users who want to inspect the reusable modelling layer rather than only reproduce figures, the repository also exposes configurable model families and preserved workflow scripts.

List configurable model families:

```powershell
python run_model.py list-models
```

List preserved workflows:

```powershell
python run_model.py list-workflows
```

This modelling route includes:

- deterministic candidate screening
- tree-wise von Bertalanffy fitting
- Bayesian base, init, alpha, and full model branches
- preserved project workflows for validation, updating, and forecasting

For the detailed mapping between model names, scripts, and outputs, see [MODEL_CATALOG.md](./MODEL_CATALOG.md).

## Data And Outputs

- The processed public dataset is in [data/long_data_for_tree.csv](./data/long_data_for_tree.csv).
- Bundled reproduction assets are stored in [reproduction_assets/](./reproduction_assets/).
- Bundled paper-side results and weights are stored under [output/](./output/).

The repository is organized so that paper-figure reproduction can reuse fixed assets directly, without requiring users to regenerate every intermediate result from scratch.

## Additional Documentation

- [PAPER_FIGURE_GUIDE.md](./PAPER_FIGURE_GUIDE.md): figure-by-figure mapping from repository assets to paper outputs
- [MODEL_CATALOG.md](./MODEL_CATALOG.md): model families, preserved workflows, and output locations
- [REVISION_GUIDE.md](./REVISION_GUIDE.md): manuscript-revision support notes for the archived revision workflow

## Notes

- `reproduce_paper.py` is the best entry point for most external users.
- The public package includes both reproducibility assets and reusable modelling code, but the figure-reproduction path is the most self-contained workflow.
- Some scripts under `pycode/` are preserved project workflows rather than polished end-user APIs.
