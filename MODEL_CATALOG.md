# Model Catalog

This file maps the paper models to the publish-facing code.

## Route 2 Model Families

These are the main configurable model families exposed by `code_publish/run_model.py run-model`.

| Model family | Meaning | Main code | Default output |
| --- | --- | --- | --- |
| `candidate_screen` | deterministic multi-curve screening | `code_publish/model/growth_curves.py` | `code_publish/output/model_runs/candidate_screen/` |
| `tree_vb` | deterministic tree-wise von Bertalanffy fit | `code_publish/model/growth_curves.py` | `code_publish/output/model_runs/tree_vb/` |
| `bayes_base` | base hierarchical Bayesian model | `code_publish/model/bayesian_models.py` | `code_publish/output/model_runs/bayes_base/` |
| `bayes_init` | init branch in paper | `code_publish/model/bayesian_models.py` | `code_publish/output/model_runs/bayes_init/` |
| `bayes_alpha` | alpha branch in paper | `code_publish/model/bayesian_models.py` | `code_publish/output/model_runs/bayes_alpha/` |
| `bayes_full` | full paper model with ARIMA-assisted residual structure | `code_publish/model/bayesian_models.py` | `code_publish/output/model_runs/bayes_full/` |

## Preserved Original-Style Workflows

These are preserved under `code_publish/pycode/` and exposed by `code_publish/run_model.py run-workflow`.

| Workflow | Meaning | Main script |
| --- | --- | --- |
| `grow_result_01` | direct 01 paper screening script | `code_publish/pycode/01_fit_grow_result.py` |
| `tree_vb_03` | direct 03 tree-wise fit script | `code_publish/pycode/03_fit_tree_vonbertalanffy.py` |
| `bayes_base_04` | direct 04 base model script | `code_publish/pycode/04_bayes_base_model.py` |
| `bayes_full_05` | direct 05 full model script | `code_publish/pycode/05_bayes_full_model.py` |
| `logo_cv_06` | LOGO validation | `code_publish/pycode/06_bayes_logo_cv.py` |
| `stepwise_update_07` | posterior-to-prior sequential updating | `code_publish/pycode/07_bayes_stepwise_update.py` |
| `bayes_alpha_10` | direct 10 alpha branch script | `code_publish/pycode/10_bayes_alpha_model.py` |
| `bayes_init_11` | direct 11 init branch script | `code_publish/pycode/11_bayes_init_model.py` |
| `extended_validation_14` | extended validation | `code_publish/pycode/14_bayes_extended_validation.py` |
| `stepwise_forecast_15` | extrapolation and forecasting | `code_publish/pycode/15_stepwise_growth_forecast.py` |
| `incremental_tree_16` | tree-wise incremental updating | `code_publish/pycode/16_incremental_tree_validation.py` |
| `incremental_group_17` | group-wise incremental updating | `code_publish/pycode/17_incremental_group_validation.py` |

## Bundled Paper Weights And Results

The bundled assets that serve Route 1 are stored here:

- `code_publish/output/weights/2026-07-10/bayes_models/`
- `code_publish/output/weights/2026-07-10/fig6_logo/`
- `code_publish/output/weights/2026-07-10/fig7/`
- `code_publish/output/results/2026-07-10/fig6/`

These bundled assets are the publish-side source of truth for paper figure reproduction.
