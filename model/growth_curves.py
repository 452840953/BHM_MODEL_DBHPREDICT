from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


@dataclass
class CurveFitResult:
    sample: str
    model: str
    r2: float
    rmse: float
    params: dict
    status: str


def gompertz(t: np.ndarray, k: float, b: float) -> np.ndarray:
    return k * np.exp(-np.exp(-b * t))


def mitscherlich(t: np.ndarray, A: float, m: float) -> np.ndarray:
    return A * (1 - np.exp(-m * t))


def logistic(t: np.ndarray, C: float, p: float, q: float) -> np.ndarray:
    return C / (1 + np.exp(p - q * t))


def richards(t: np.ndarray, A: float, b: float, k: float, m: float) -> np.ndarray:
    inner = 1 - b * np.exp(-k * t)
    inner = np.clip(inner, 1e-12, None)
    return A * inner ** (1 / (1 - m))


def weibull(t: np.ndarray, A: float, b: float, c: float) -> np.ndarray:
    return A * (1 - np.exp(-((t / b) ** c)))


def von_bertalanffy(t: np.ndarray, A: float, k: float) -> np.ndarray:
    return A * (1 - np.exp(-k * t)) ** 3


def _safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return float(1 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def _fit_curve(
    func: Callable[..., np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    p0: tuple[float, ...],
    bounds: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    maxfev: int = 10000,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        kwargs = {"p0": p0, "maxfev": maxfev}
        if bounds is not None:
            kwargs["bounds"] = bounds
        popt, _ = curve_fit(func, t, y, **kwargs)
        pred = func(t, *popt)
        if np.any(~np.isfinite(pred)):
            return None
        return np.asarray(popt, dtype=float), np.asarray(pred, dtype=float)
    except Exception:
        return None


def fit_candidate_models(tree_df: pd.DataFrame) -> list[CurveFitResult]:
    t = tree_df["Time"].to_numpy(dtype=float)
    y = tree_df["Diameter"].to_numpy(dtype=float)
    sample = str(tree_df["Sample"].iloc[0])
    max_y = float(np.max(y))

    specs: list[tuple[str, Callable[..., np.ndarray], tuple[float, ...], tuple[tuple[float, ...], tuple[float, ...]] | None]] = [
        ("Gompertz", gompertz, (max(max_y, 1e-6), 0.1), ((1e-8, 1e-8), (np.inf, np.inf))),
        ("Mitscherlich", mitscherlich, (max(max_y, 1e-6), 0.2), ((1e-8, 1e-8), (np.inf, np.inf))),
        ("Logistic", logistic, (max(max_y, 1e-6), 1.0, 0.2), ((1e-8, -np.inf, 1e-8), (np.inf, np.inf, np.inf))),
        ("Richards", richards, (max(max_y, 1e-6), 0.5, 0.2, 0.2), ((1e-8, 1e-8, 1e-8, 1e-8), (np.inf, np.inf, np.inf, 0.999999))),
        ("Weibull", weibull, (max(max_y, 1e-6), 1.0, 2.0), ((1e-8, 1e-8, 1e-8), (np.inf, np.inf, np.inf))),
        ("vonBertalanffy", von_bertalanffy, (max(max_y, 1e-6), 0.2), ((1e-8, 1e-8), (np.inf, np.inf))),
    ]

    results: list[CurveFitResult] = []
    for model_name, func, p0, bounds in specs:
        fitted = _fit_curve(func, t, y, p0=p0, bounds=bounds)
        if fitted is None:
            results.append(
                CurveFitResult(
                    sample=sample,
                    model=model_name,
                    r2=float("nan"),
                    rmse=float("nan"),
                    params={},
                    status="fail",
                )
            )
            continue
        popt, pred = fitted
        results.append(
            CurveFitResult(
                sample=sample,
                model=model_name,
                r2=_safe_r2(y, pred),
                rmse=_safe_rmse(y, pred),
                params={f"p{i+1}": float(v) for i, v in enumerate(popt)},
                status="ok",
            )
        )
    return results


def fit_tree_von_bertalanffy(tree_df: pd.DataFrame) -> CurveFitResult:
    t = tree_df["Time"].to_numpy(dtype=float)
    y = tree_df["Diameter"].to_numpy(dtype=float)
    sample = str(tree_df["Sample"].iloc[0])
    max_y = float(np.max(y))
    fitted = _fit_curve(
        von_bertalanffy,
        t,
        y,
        p0=(max(max_y, 1e-6), 0.2),
        bounds=((1e-8, 1e-8), (np.inf, np.inf)),
    )
    if fitted is None:
        return CurveFitResult(sample=sample, model="vonBertalanffy", r2=float("nan"), rmse=float("nan"), params={}, status="fail")
    popt, pred = fitted
    return CurveFitResult(
        sample=sample,
        model="vonBertalanffy",
        r2=_safe_r2(y, pred),
        rmse=_safe_rmse(y, pred),
        params={"A": float(popt[0]), "k": float(popt[1])},
        status="ok",
    )

