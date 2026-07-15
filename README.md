# code_publish

`code_publish` is the publish-facing package for this project.

It only exposes two routes:

1. `Route 1`: reproduce the paper figures from bundled data, bundled weights, and bundled result tables
2. `Route 2`: run configurable models and preserved paper workflows on your own data and prior settings

## Environment

All commands should be run with:

```powershell
F:\anaconda\envs\bayes_env\python.exe
```

## Structure

- `config/`
  - default runtime config
  - model presets
  - route registries
- `data/`
  - bundled release data
- `model/`
  - reusable deterministic and Bayesian model definitions
- `pycode/`
  - preserved script-level implementations from the cleaned migration
- `output/`
  - bundled weights
  - bundled result tables
  - generated figures
  - user model outputs
- `reproduce_paper.py`
  - Route 1 entry point
- `run_model.py`
  - Route 2 entry point

## Route 1

Use Route 1 when you want to rebuild the paper figures without retraining.

Route 1 is pinned to immutable paper-reproduction assets under:

- `code_publish/reproduction_assets/`
- `code_publish/config/paper_reproduction_manifest.json`

This route should stay stable even if you later run Route 2 and generate new model outputs.

List supported figures:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py list
```

Check bundled inputs and current figure outputs:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py status
```

Render one figure:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run --name fig7
```

Render all supported figures:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\reproduce_paper.py run-all
```

## Route 2

Use Route 2 when you want to fit the paper models again, change priors, swap data, or run validation and forecasting workflows.

Route 2 is the model-code branch for open use by others.

- It should be treated as independent from paper-figure reproduction.
- If you train new models, save new traces, or change priors, that should not rewrite the fixed Route 1 assets.
- Route 2 outputs are meant to be consumed explicitly, either by downstream analysis scripts or by Route 1 only when you pass custom arguments on purpose.

List configurable model families:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py list-models
```

List preserved original-style workflows:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py list-workflows
```

Train one configurable model family:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py run-model --name bayes_full
```

Train one model family with custom priors:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py run-model --name bayes_full --config code_publish\config\default_config.json --params-file your_priors.json
```

Run one preserved workflow script:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py run-workflow --name stepwise_forecast_15
```

## Revision Support

The publish package also contains revision-support scripts that reuse the archived paper assets instead of retraining:

- `pycode/24_revision_validation_analysis.py`
  - computes interval-width summaries, increment-level RMSE/bias, and weighted-R2 sensitivity from the bundled Fig. 6 assets
- `pycode/25_revision_posterior_checks.py`
  - audits the paper-pinned posterior for AR(2) stationarity and posterior-vs-prior shifts used in the Table 3 discussion
- outputs are written under `code_publish/output/revision/`

These scripts are intended to support manuscript revision and response-to-reviewers work. They do not overwrite the fixed paper-reproduction assets.

## Key Notes

- Route 1 is figure-focused and does not retrain by default.
- Route 2 is model-focused and keeps generated traces and summaries under `code_publish/output/`.
- Route 1 uses fixed reproduction assets and should not be used as the source of truth for reusable model training code.
- The bundled paper assets live under:
  - `code_publish/reproduction_assets/`
  - `code_publish/output/results/`
- The detailed paper mapping is documented in:
  - `code_publish/PAPER_FIGURE_GUIDE.md`
  - `code_publish/MODEL_CATALOG.md`
