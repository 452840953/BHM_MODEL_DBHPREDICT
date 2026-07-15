# output

This folder holds both bundled paper assets and new user-generated outputs.

## Bundled Paper Assets

- `weights/`
  - bundled paper traces and summaries used by Route 1
- `results/`
  - bundled paper validation and extrapolation tables used by Route 1
- `figures/`
  - rendered paper figures

## User-Generated Outputs

- `model_runs/`
  - configurable model-family outputs from Route 2
- `bayes/`
  - preserved workflow outputs from original-style scripts
- `tree_vonbertalanffy/`
  - preserved deterministic baseline outputs
- `grow_result.csv`
  - bundled and regenerated screening table used for Fig. 3b

## Intended Rule

1. Route 2 produces traces, summaries, validation tables, and forecasts.
2. Route 1 reuses those artifacts or the bundled paper assets to draw figures.
