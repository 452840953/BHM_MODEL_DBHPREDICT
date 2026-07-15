# Revision Guide

This file documents the revision-support analyses added for the current manuscript revision.

All commands should be run with:

```powershell
F:\anaconda\envs\bayes_env\python.exe
```

## Validation Revision Analysis

This analysis reuses the bundled Figure 6 assets and adds:

- interval-width summaries
- increment-level RMSE and bias
- multi-level empirical coverage
- uncertainty-weighted `R^2` sensitivity to the cap parameter `c`

Run:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\pycode\24_revision_validation_analysis.py
```

Outputs:

- `code_publish/output/revision/validation/validation_tree_metrics.csv`
- `code_publish/output/revision/validation/validation_overall_summary.csv`
- `code_publish/output/revision/validation/weighted_r2_sensitivity_summary.csv`
- `code_publish/output/revision/validation/revision_validation_metrics.png`

## Posterior Revision Checks

This analysis reuses the paper-reproduction posterior currently pinned for Fig. 5 / Table 3 and adds:

- `rho1` / `rho2` posterior extraction
- AR(2) stationarity-share check across posterior draws

Run:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\pycode\25_revision_posterior_checks.py
```

Outputs:

- `code_publish/output/revision/posterior/rho_posterior_summary.csv`
- `code_publish/output/revision/posterior/ar2_stationarity_checks.csv`
- `code_publish/output/revision/posterior/ar2_stationarity_checks.json`

## Notes

- These revision scripts do not retrain the paper models.
- They are tied to the bundled reproduction assets already used by `Route 1`.
- They are meant to support manuscript revision text, supplementary tables, and revised figure captions without changing the stable open-use model route.
