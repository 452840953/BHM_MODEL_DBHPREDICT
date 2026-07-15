# model

This folder contains the reusable model definitions used by Route 2.

## Main Files

- `growth_curves.py`
  - deterministic candidate curves
  - tree-wise von Bertalanffy fitting
- `bayesian_models.py`
  - base, init, alpha, and full Bayesian model definitions
- `arima_tools.py`
  - ARIMA order summarization and residual-prior estimation for the full model
- `registry.py`
  - model-family registry used by `code_publish/run_model.py`

## Relation To The Paper

- deterministic screening supports Fig. 3b upstream
- the full Bayesian branch supports Fig. 4a, Fig. 4b, and Fig. 5 upstream
- LOGO, forecasting, and incremental updating workflows feed Fig. 6 and Fig. 7
