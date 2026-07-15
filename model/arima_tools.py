from __future__ import annotations

from dataclasses import dataclass
from collections import Counter

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf


@dataclass
class ArimaSelection:
    Tree: str
    ADF_p_value: float
    Differencing_d: int
    order: tuple[int, int, int]
    Best_AIC: float
    Ljung_Box_p: float
    White_noise_residuals: bool
    ar_params: list[float]
    ma_params: list[float]


def select_arima_order(series: np.ndarray, max_p: int = 2, max_q: int = 2) -> tuple[tuple[int, int, int], float, float, float, np.ndarray, np.ndarray]:
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 5:
        return (0, 0, 0), float("nan"), float("nan"), float("nan"), np.array([]), np.array([])

    try:
        adf_pvalue = float(adfuller(series)[1])
    except Exception:
        adf_pvalue = 1.0
    d = 0 if adf_pvalue < 0.05 else 1

    best_fit = None
    best_order = (0, d, 0)
    best_aic = float("inf")

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                fitted = ARIMA(series, order=(p, d, q)).fit()
            except Exception:
                continue
            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_fit = fitted
                best_order = (p, d, q)
                best_aic = float(fitted.aic)

    if best_fit is None:
        return (0, d, 0), adf_pvalue, float("inf"), float("nan"), np.array([]), np.array([])

    resid = np.asarray(best_fit.resid, dtype=float)
    try:
        lag = max(1, min(10, resid.size // 2))
        lb_pvalue = float(acorr_ljungbox(resid, lags=[lag], return_df=True)["lb_pvalue"].iloc[0])
    except Exception:
        lb_pvalue = float("nan")

    ar_params = np.asarray(getattr(best_fit, "arparams", np.array([])), dtype=float)
    ma_params = np.asarray(getattr(best_fit, "maparams", np.array([])), dtype=float)
    return best_order, adf_pvalue, best_aic, lb_pvalue, ar_params, ma_params


def summarize_arima_by_tree(
    residual_df: pd.DataFrame,
    max_p: int = 2,
    max_q: int = 2,
    tree_col: str = "Sample",
    time_col: str = "Time",
    resid_col: str = "Residual",
) -> pd.DataFrame:
    rows = []
    for sample, sub_df in residual_df.groupby(tree_col, sort=False):
        ordered = sub_df.sort_values(time_col)
        series = ordered[resid_col].to_numpy(dtype=float)
        order, adf_pvalue, aic, lb_pvalue, ar_params, ma_params = select_arima_order(series, max_p=max_p, max_q=max_q)
        rows.append(
            ArimaSelection(
                Tree=str(sample),
                ADF_p_value=adf_pvalue,
                Differencing_d=order[1],
                order=order,
                Best_AIC=aic,
                Ljung_Box_p=lb_pvalue,
                White_noise_residuals=bool(np.isfinite(lb_pvalue) and lb_pvalue > 0.05),
                ar_params=ar_params.tolist(),
                ma_params=ma_params.tolist(),
            ).__dict__
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["ARIMA(p,d,q)"] = result["order"].apply(lambda x: tuple(x))
        result = result.rename(
            columns={
                "ADF_p_value": "ADF p-value",
                "Differencing_d": "Differencing d",
                "Best_AIC": "Best AIC",
                "Ljung_Box_p": "Ljung-Box p",
                "White_noise_residuals": "White noise residuals",
            }
        )
        result = result[
            [
                "Tree",
                "ADF p-value",
                "Differencing d",
                "ARIMA(p,d,q)",
                "Best AIC",
                "Ljung-Box p",
                "White noise residuals",
                "order",
                "ar_params",
                "ma_params",
            ]
        ]
    return result


def choose_common_ar_order(selection_df: pd.DataFrame, default: int = 2, strategy: str = "mode") -> int:
    if selection_df.empty:
        return default
    p_values = [int(order[0]) for order in selection_df["order"].tolist() if isinstance(order, (list, tuple)) and len(order) >= 1]
    if not p_values:
        return default
    strategy = strategy.lower().strip()
    if strategy == "max":
        return int(max(p_values))
    if strategy == "min":
        return int(min(p_values))
    if strategy == "median":
        return int(np.median(p_values))
    counts = Counter(p_values)
    max_count = max(counts.values())
    candidates = [p for p, c in counts.items() if c == max_count]
    return int(max(candidates))


def estimate_rho_priors(selection_df: pd.DataFrame, ar_order: int) -> tuple[list[float], list[float]]:
    if selection_df.empty or ar_order <= 0:
        return [], []
    means: list[float] = []
    sds: list[float] = []
    for lag in range(ar_order):
        values = []
        for params in selection_df["ar_params"].tolist():
            if isinstance(params, list) and len(params) > lag:
                values.append(float(params[lag]))
        if values:
            means.append(float(np.mean(values)))
            sds.append(float(np.std(values, ddof=1) if len(values) > 1 else 0.1))
        else:
            means.append(0.0)
            sds.append(0.1)
    return means, sds


def build_residual_dataframe(df: pd.DataFrame, residual_values: np.ndarray) -> pd.DataFrame:
    out = df[["Sample", "Time"]].copy()
    out["Residual"] = np.asarray(residual_values, dtype=float)
    return out
