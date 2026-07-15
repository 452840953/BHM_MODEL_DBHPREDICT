# pycode

This folder keeps the preserved script-level implementations.

It is no longer the primary user interface. The primary user interface is:

1. `code_publish/reproduce_paper.py`
2. `code_publish/run_model.py`

## Figure Scripts Used By Route 1

- `02_plot_grow_result_heatmap.py`
- `13_bayes_model_compare.py`
- `18_arima_selection_plot.py`
- `19_bayes_fig7_parameter_evolution.py`
- `20_bayes_fig5_mcmc_diagnostics.py`
- `21_bayes_fig6_logo_results.py`

## Preserved Workflow Scripts Used By Route 2

- `01_fit_grow_result.py`
- `03_fit_tree_vonbertalanffy.py`
- `04_bayes_base_model.py`
- `05_bayes_full_model.py`
- `06_bayes_logo_cv.py`
- `07_bayes_stepwise_update.py`
- `10_bayes_alpha_model.py`
- `11_bayes_init_model.py`
- `14_bayes_extended_validation.py`
- `15_stepwise_growth_forecast.py`
- `16_incremental_tree_validation.py`
- `17_incremental_group_validation.py`

## Notes

- These files are preserved so users can inspect the script-level migration from the notebook and old code.
- For normal use, prefer the two top-level route entry points instead of calling every script manually.
