from __future__ import annotations

from typing import Callable

import numpy as np
import pymc as pm
import pytensor.tensor as pt


def _vb_func(t, eta_param, gamma_param, m_param):
    return (eta_param / gamma_param) ** (1 / (1 - m_param)) * (
        1 - pm.math.exp(-gamma_param * (1 - m_param) * t)
    ) ** (1 / (1 - m_param))


def _resolve_prior(priors: dict | None, name: str, default_dist: str, default_kwargs: dict, shape: int | None = None):
    spec = dict(default_kwargs)
    if priors and name in priors:
        user_spec = dict(priors[name])
        default_dist = user_spec.pop("dist", default_dist)
        spec.update(user_spec)
    dist = getattr(pm, default_dist)
    if shape is None:
        return dist(name, **spec)
    return dist(name, shape=shape, **spec)


def _apply_ar_correction(mu, diameter, rho, ar_order: int):
    adjusted = mu
    for lag in range(1, ar_order + 1):
        lagged_residual = pt.concatenate(
            [
                pt.zeros((lag,), dtype=mu.dtype),
                diameter[:-lag] - mu[:-lag],
            ]
        )
        adjusted = adjusted + rho[lag - 1] * lagged_residual
    return adjusted


def build_base_model(
    time: np.ndarray,
    diameter: np.ndarray,
    sample_idx: np.ndarray,
    n_samples: int,
    priors: dict | None = None,
) -> pm.Model:
    with pm.Model() as model:
        gamma = _resolve_prior(priors, "gamma", "HalfNormal", {"sigma": 0.2})
        eta_mu = _resolve_prior(priors, "eta_mu", "HalfNormal", {"sigma": 1.0})
        eta_sd = _resolve_prior(priors, "eta_sd", "HalfNormal", {"sigma": 1.0})
        eta = _resolve_prior(priors, "eta", "Normal", {"mu": eta_mu, "sigma": eta_sd}, shape=n_samples)
        m_mu = _resolve_prior(priors, "m_mu", "Normal", {"mu": 0.5, "sigma": 0.5})
        m_sd = _resolve_prior(priors, "m_sd", "HalfNormal", {"sigma": 0.5})
        m_raw = _resolve_prior(priors, "m_raw", "Normal", {"mu": m_mu, "sigma": m_sd}, shape=n_samples)
        m = pm.Deterministic("m", pm.math.sigmoid(m_raw))
        mu = _vb_func(time, eta[sample_idx], gamma, m[sample_idx])
        pm.Deterministic("mu", mu)
        sigma = _resolve_prior(priors, "sigma", "HalfNormal", {"sigma": 1.0})
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=diameter)
    return model


def build_init_model(
    time: np.ndarray,
    diameter: np.ndarray,
    sample_idx: np.ndarray,
    n_samples: int,
    priors: dict | None = None,
) -> pm.Model:
    with pm.Model() as model:
        gamma = _resolve_prior(priors, "gamma", "Normal", {"mu": 0.2, "sigma": 0.2})
        eta_mu = _resolve_prior(priors, "eta_mu", "Normal", {"mu": 1.0, "sigma": 1.0})
        eta_sd = _resolve_prior(priors, "eta_sd", "Normal", {"mu": 1.0, "sigma": 1.0})
        sigma_0 = _resolve_prior(priors, "sigma_0", "Normal", {"mu": 1.0, "sigma": 1.0})
        alpha = _resolve_prior(priors, "alpha", "Normal", {"mu": 0.5, "sigma": 1.0})
        m = _resolve_prior(priors, "m", "Beta", {"alpha": 2, "beta": 2}, shape=n_samples)
        eta = _resolve_prior(priors, "eta", "Normal", {"mu": eta_mu, "sigma": eta_sd}, shape=n_samples)
        mu = _vb_func(time, eta[sample_idx], gamma, m[sample_idx])
        pm.Deterministic("mu", mu)
        sigma = sigma_0
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=diameter)
    return model


def build_alpha_model(
    time: np.ndarray,
    diameter: np.ndarray,
    sample_idx: np.ndarray,
    n_samples: int,
    priors: dict | None = None,
) -> pm.Model:
    with pm.Model() as model:
        gamma = _resolve_prior(priors, "gamma", "Normal", {"mu": 0.2, "sigma": 0.2})
        eta_mu = _resolve_prior(priors, "eta_mu", "Normal", {"mu": 1.0, "sigma": 1.0})
        eta_sd = _resolve_prior(priors, "eta_sd", "Normal", {"mu": 1.0, "sigma": 1.0})
        sigma_0 = _resolve_prior(priors, "sigma_0", "Normal", {"mu": 1.0, "sigma": 1.0})
        alpha = _resolve_prior(priors, "alpha", "Normal", {"mu": 0.5, "sigma": 1.0})
        m = _resolve_prior(priors, "m", "Beta", {"alpha": 2, "beta": 2}, shape=n_samples)
        eta = _resolve_prior(priors, "eta", "Normal", {"mu": eta_mu, "sigma": eta_sd}, shape=n_samples)
        mu = _vb_func(time, eta[sample_idx], gamma, m[sample_idx])
        pm.Deterministic("mu", mu)
        sigma = sigma_0 + alpha * time
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=diameter)
    return model


def build_full_model(
    time: np.ndarray,
    diameter: np.ndarray,
    sample_idx: np.ndarray,
    n_samples: int,
    priors: dict | None = None,
    ar_order: int = 2,
    rho_means: list[float] | None = None,
    rho_sds: list[float] | None = None,
) -> pm.Model:
    with pm.Model() as model:
        gamma = _resolve_prior(priors, "gamma", "Normal", {"mu": 0.2, "sigma": 0.2})
        eta_mu = _resolve_prior(priors, "eta_mu", "Normal", {"mu": 1.0, "sigma": 1.0})
        eta_sd = _resolve_prior(priors, "eta_sd", "Normal", {"mu": 1.0, "sigma": 1.0})
        sigma_0 = _resolve_prior(priors, "sigma_0", "Normal", {"mu": 1.0, "sigma": 1.0})
        alpha = _resolve_prior(priors, "alpha", "Normal", {"mu": 0.5, "sigma": 1.0})
        rho_means = rho_means or [0.270, 0.126]
        rho_sds = rho_sds or [0.475, 0.345]
        m = _resolve_prior(priors, "m", "Beta", {"alpha": 2, "beta": 2}, shape=n_samples)
        eta = _resolve_prior(priors, "eta", "Normal", {"mu": eta_mu, "sigma": eta_sd}, shape=n_samples)
        mu = _vb_func(time, eta[sample_idx], gamma, m[sample_idx])
        pm.Deterministic("mu", mu)
        sigma = sigma_0 + alpha * time
        if ar_order > 0:
            rho = pm.Normal(
                "rho",
                mu=np.asarray(rho_means[:ar_order], dtype=float),
                sigma=np.asarray(rho_sds[:ar_order], dtype=float),
                shape=ar_order,
            )
            mu_ar = pm.Deterministic("mu_ar", _apply_ar_correction(mu, diameter, rho, ar_order))
        else:
            mu_ar = mu
        pm.Deterministic("mu_adjusted", mu_ar)
        pm.Normal("y_obs", mu=mu_ar, sigma=sigma, observed=diameter)
    return model


def sample_model(
    build_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], pm.Model],
    time: np.ndarray,
    diameter: np.ndarray,
    sample_idx: np.ndarray,
    n_samples: int,
    priors: dict | None = None,
    model_kwargs: dict | None = None,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.95,
) -> "arviz.InferenceData":
    model = build_fn(time, diameter, sample_idx, n_samples, priors=priors, **(model_kwargs or {}))
    with model:
        return pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
        )
