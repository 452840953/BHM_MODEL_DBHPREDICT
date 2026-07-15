from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pymc as pm

from .bayesian_models import build_alpha_model, build_base_model, build_full_model, build_init_model
from .growth_curves import fit_candidate_models, fit_tree_von_bertalanffy


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str
    description: str
    entry: Callable
    supports_priors: bool = False


MODEL_REGISTRY = {
    "candidate_screen": ModelSpec(
        name="candidate_screen",
        kind="deterministic",
        description="Fit the candidate growth curves tree by tree.",
        entry=fit_candidate_models,
    ),
    "tree_vb": ModelSpec(
        name="tree_vb",
        kind="deterministic",
        description="Fit the tree-level von Bertalanffy baseline.",
        entry=fit_tree_von_bertalanffy,
    ),
    "bayes_base": ModelSpec(
        name="bayes_base",
        kind="bayesian",
        description="Base hierarchical Bayesian model.",
        entry=build_base_model,
        supports_priors=True,
    ),
    "bayes_init": ModelSpec(
        name="bayes_init",
        kind="bayesian",
        description="Initial Bayesian branch from the paper.",
        entry=build_init_model,
        supports_priors=True,
    ),
    "bayes_alpha": ModelSpec(
        name="bayes_alpha",
        kind="bayesian",
        description="Time-trend-adjusted Bayesian branch.",
        entry=build_alpha_model,
        supports_priors=True,
    ),
    "bayes_full": ModelSpec(
        name="bayes_full",
        kind="bayesian",
        description="Full Bayesian model with ARIMA-selected inertia correction.",
        entry=build_full_model,
        supports_priors=True,
    ),
}
