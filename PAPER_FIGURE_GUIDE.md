# Paper Figure Guide

This file explains how `code_publish` maps to the paper figures.

All commands below use:

```powershell
F:\anaconda\envs\bayes_env\python.exe
```

## Recommended Pattern

If you only want paper figures, use Route 1:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py list
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py status
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig6
```

If you first train or validate your own models under Route 2 and then want to draw a figure from those new artifacts, pass extra script arguments after `--`.

Route 1 and Route 2 are intentionally separated:

- Route 1 uses fixed paper-reproduction assets under `code_publish/reproduction_assets/`.
- Route 2 is the reusable model-code path for external users and should not be silently affected by Route 1 decisions.

## Figure Mapping

### Fig. 3b

- Meaning:
  - growth-model screening heatmap from `grow_result.csv`
- Main scripts:
  - `code_publish/pycode/01_fit_grow_result.py`
  - `code_publish/pycode/02_plot_grow_result_heatmap.py`
- Route 1 command:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig3b
```

- Bundled input:
  - `code_publish/output/grow_result.csv`
- Standard output:
  - `code_publish/output/figures/fig3/figure3b_grow_result_heatmap.png`

### Fig. 4a

- Meaning:
  - paper heatmap of residual ACF/PACF values
- Main script:
  - `code_publish/pycode/18_arima_selection_plot.py`
- Route 1 command:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig4a
```

- Bundled input:
  - `code_publish/reproduction_assets/fig4a/fig4a_paper_matrix_long.csv`
  - `code_publish/reproduction_assets/fig4a/paper_source_heatmap.png`
- Standard output:
  - `code_publish/output/figures/fig4a/arima_selection_fig4a.png`

- Notes:
  - Route 1 no longer rebuilds Fig. 4a by recomputing ACF/PACF from residuals.
  - It now uses the paper-image-extracted matrix asset to stay aligned with the recovered figure source.
  - If you want a fresh recomputation from residuals for model-analysis purposes, call the script directly with `--source-mode recompute`.

### Fig. 4b

- Meaning:
  - deterministic vs selected Bayesian branch comparison
- Main script:
  - `code_publish/pycode/13_bayes_model_compare.py`
- Route 1 command:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig4b
```

- Bundled inputs:
  - `code_publish/output/weights/2026-07-10/bayes_models/full/trace_full_model.nc`
  - `code_publish/output/weights/2026-07-10/bayes_models/init/trace_full_model.nc`
  - `code_publish/output/weights/2026-07-10/bayes_models/alpha/trace_full_model.nc`
- Standard outputs:
  - `code_publish/output/figures/fig4b/von_bertalanffy_fits.png`
  - `code_publish/output/figures/fig4b/r2_bayes_vs_deterministic_multiple.csv`

### Fig. 5

- Meaning:
  - MCMC diagnostics for the paper-reproduction posterior chosen as closest to Table 3
- Main script:
  - `code_publish/pycode/20_bayes_fig5_mcmc_diagnostics.py`
- Route 1 command:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig5
```

- Bundled inputs:
  - `code_publish/config/paper_reproduction_manifest.json`
  - `code_publish/reproduction_assets/fig5/table3_closest_posterior/trace_full_model.nc`
  - `code_publish/reproduction_assets/fig5/table3_closest_posterior/summary_full_model.csv`
- Standard output:
  - `code_publish/output/figures/fig5/figure5_mcmc_diagnostics.png`

- Notes:
  - Route 1 no longer auto-selects among multiple `summary_full_model.csv` candidates.
  - It is pinned to the posterior family identified by the audit as the closest available match to paper Table 3.

### Fig. 6

- Meaning:
  - LOGO validation and extrapolation results
- Main script:
  - `code_publish/pycode/21_bayes_fig6_logo_results.py`
- Route 1 command:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig6
```

- Bundled inputs:
  - `code_publish/output/results/2026-07-10/fig6/all_extended_results.csv`
  - `code_publish/output/weights/2026-07-10/fig6_logo/conditional_sampling_results.csv`
- Standard output:
  - `code_publish/output/figures/fig6/figure6_logo_results.png`

### Fig. 7

- Meaning:
  - posterior updating under tree-wise and age-wise accumulation
- Main script:
  - `code_publish/pycode/19_bayes_fig7_parameter_evolution.py`
- Route 1 command:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig7
```

- Bundled inputs:
  - `code_publish/output/weights/2026-07-10/fig7/trace_tree_*.nc`
  - `code_publish/output/weights/2026-07-10/fig7/groupwise/trace_group_*.nc`
- Standard output:
  - `code_publish/output/figures/fig7/figure7_parameter_updates.png`

## Use New Route 2 Artifacts With Route 1

Route 1 uses bundled assets by default, but you can point it to newly trained artifacts.

Example for Fig. 5 with a newly trained full model:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig5 -- --source-mode explicit --trace path\\to\\trace_full_model.nc --summary path\\to\\summary_full_model.csv
```

Example for Fig. 4b with custom full/init/alpha traces:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig4b -- --full-trace full.nc --init-trace init.nc --alpha-trace alpha.nc
```

Example for Fig. 4a with a fresh residual-based recomputation:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\pycode\18_arima_selection_plot.py --source-mode recompute --residuals your_residuals.csv --orders your_orders.csv --output-dir your_output_dir
```
