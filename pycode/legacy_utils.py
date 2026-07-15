from __future__ import annotations

from pathlib import Path

import numpy as np


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd(),
        Path.cwd().parent,
        Path.cwd().parent.parent,
        here.parent,
        here.parent.parent,
    ]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def estimate_beta_params(mean: float, var: float) -> tuple[float, float]:
    mean = float(np.clip(mean, 1e-6, 1 - 1e-6))
    var = float(max(var, 1e-8))
    tmp = mean * (1 - mean) / var - 1
    alpha = mean * tmp
    beta = (1 - mean) * tmp
    return float(max(alpha, 1e-3)), float(max(beta, 1e-3))


def classify_tree_age_by_sample(sample_name: str) -> str:
    if sample_name in ["EB2-1", "EB2-2", "EB2-3", "EB2-4", "EB2-5", "EB2-6"]:
        return "Young"
    if sample_name in ["EB2-7", "EB2-8", "EB2-9", "EB2-10", "EB2-11", "EB2-12"]:
        return "Old"
    return "Middle"


def vb_func(t, eta, gamma, m):
    return (eta / gamma) ** (1 / (1 - m)) * (1 - np.exp(-gamma * (1 - m) * t)) ** (1 / (1 - m))


def vb_func_pm(t, eta, gamma, m):
    import pymc as pm

    return (eta / gamma) ** (1 / (1 - m)) * (1 - pm.math.exp(-gamma * (1 - m) * t)) ** (1 / (1 - m))

