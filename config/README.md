# Configuration

This folder contains the publish-facing configuration.

## Files

- `default_config.json`
  - default data path
  - default output root
  - paper model defaults
  - prior specifications
- `presets/`
  - model-specific lightweight presets
- `reproduce_registry.json`
  - Route 1 figure registry
- `workflow_registry.json`
  - Route 2 model and workflow registry

## Typical Use

Run a model family with the default config:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py run-model --name bayes_full --config code_publish\config\default_config.json
```

Run a model family with a smaller preset:

```powershell
F:\anaconda\envs\bayes_env\python.exe code_publish\run_model.py run-model --name bayes_full --config code_publish\config\presets\bayes_full.json
```

If you want to change priors only, keep the runtime block unchanged and edit the `priors` block for the target model.
