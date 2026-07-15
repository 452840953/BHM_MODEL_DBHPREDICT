from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from sklearn.metrics import mean_squared_error, r2_score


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
    alpha = ((1 - mean) / var - 1 / mean) * mean**2
    beta = alpha * (1 / mean - 1)
    alpha = float(max(alpha, 1e-3))
    beta = float(max(beta, 1e-3))
    return alpha, beta


def fit_base_model(train_df: pd.DataFrame, draws: int, tune: int, chains: int, target_accept: float):
    train_df = train_df.copy()
    train_df["Sample_idx"] = pd.Categorical(train_df["Sample"]).codes
    time = train_df["Time"].to_numpy(dtype=float)
    diameter = train_df["Diameter"].to_numpy(dtype=float)
    sample_idx = train_df["Sample_idx"].to_numpy(dtype=int)
    n_samples = int(train_df["Sample_idx"].nunique())

    with pm.Model() as model:
        gamma = pm.HalfNormal("gamma", sigma=0.2)
        eta_mu = pm.HalfNormal("eta_mu", sigma=1.0)
        eta_sd = pm.HalfNormal("eta_sd", sigma=1.0)
        eta = pm.Normal("eta", mu=eta_mu, sigma=eta_sd, shape=n_samples)

        m_mu = pm.Normal("m_mu", mu=0.5, sigma=0.5)
        m_sd = pm.HalfNormal("m_sd", sigma=0.5)
        m_raw = pm.Normal("m_raw", mu=m_mu, sigma=m_sd, shape=n_samples)
        m = pm.Deterministic("m", pm.math.sigmoid(m_raw))

        def vb_func(t, eta_param, gamma_param, m_param):
            return (eta_param / gamma_param) ** (1 / (1 - m_param)) * (
                1 - pm.math.exp(-gamma_param * (1 - m_param) * t)
            ) ** (1 / (1 - m_param))

        mu = vb_func(time, eta[sample_idx], gamma, m[sample_idx])
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=diameter)
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
        )
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-one-group-out validation for the Bayesian base model.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--cond-draws", type=int, default=1000)
    parser.add_argument("--cond-tune", type=int, default=1000)
    parser.add_argument("--cond-chains", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/bayes/logo_cv.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "logo_cv")
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    unique_samples = df["Sample"].drop_duplicates().tolist()

    summary_rows = []
    prediction_rows = []

    for val_sample in unique_samples:
        train_df = df[df["Sample"] != val_sample].copy()
        val_df = df[df["Sample"] == val_sample].copy().sort_values("Time")
        if len(val_df) < 4 or len(train_df) < 4:
            continue

        val_df = val_df.reset_index(drop=True)
        split_idx = max(1, len(val_df) // 2)
        val_half = val_df.iloc[:split_idx].copy()
        val_full = val_df.copy()

        trace_base = fit_base_model(train_df, args.draws, args.tune, args.chains, args.target_accept)
        posterior = trace_base.posterior.stack(draws=("chain", "draw"))

        gamma_post = float(posterior["gamma"].mean().item())
        eta_mu_post = float(posterior["eta_mu"].mean().item())
        eta_sd_post = float(posterior["eta_sd"].mean().item())

        m_samples = posterior["m"].values.flatten()
        m_mean = float(np.mean(m_samples))
        m_var = float(np.var(m_samples))
        alpha_m, beta_m = estimate_beta_params(m_mean, m_var)

        t_half = val_half["Time"].to_numpy(dtype=float)
        y_half = val_half["Diameter"].to_numpy(dtype=float)
        t_full = val_full["Time"].to_numpy(dtype=float)
        y_full = val_full["Diameter"].to_numpy(dtype=float)

        with pm.Model() as cond_model:
            eta_new = pm.Normal("eta_new", mu=eta_mu_post, sigma=eta_sd_post)
            m_new = pm.Beta("m_new", alpha=alpha_m, beta=beta_m)

            def vb_func(t, eta_param, gamma_param, m_param):
                return (eta_param / gamma_param) ** (1 / (1 - m_param)) * (
                    1 - pm.math.exp(-gamma_param * (1 - m_param) * t)
                ) ** (1 / (1 - m_param))

            mu = vb_func(t_half, eta_new, gamma_post, m_new)
            sigma = pm.HalfNormal("sigma", sigma=1.0)
            pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_half)
            trace_cond = pm.sample(
                draws=args.cond_draws,
                tune=args.cond_tune,
                chains=args.cond_chains,
                target_accept=0.95,
                return_inferencedata=True,
            )

        post_cond = trace_cond.posterior.stack(draws=("chain", "draw"))
        eta_samples = post_cond["eta_new"].values
        m_samples_new = post_cond["m_new"].values

        preds = []
        for eta_i, m_i in zip(eta_samples, m_samples_new):
            pred = (eta_i / gamma_post) ** (1 / (1 - m_i)) * (
                1 - np.exp(-gamma_post * (1 - m_i) * t_full)
            ) ** (1 / (1 - m_i))
            preds.append(pred)
        preds = np.asarray(preds)
        pred_median = np.median(preds, axis=0)
        pred_lower = np.percentile(preds, 2.5, axis=0)
        pred_upper = np.percentile(preds, 97.5, axis=0)

        ss_tot = float(np.sum((y_full - np.mean(y_full)) ** 2))
        r2 = float(1 - np.sum((y_full - pred_median) ** 2) / ss_tot) if ss_tot > 0 else float("nan")
        rmse = float(np.sqrt(mean_squared_error(y_full, pred_median)))
        picp = float(np.mean((y_full >= pred_lower) & (y_full <= pred_upper)))
        ci_width = float(np.mean(pred_upper - pred_lower))

        summary_rows.append(
            {
                "Sample": val_sample,
                "R2": r2,
                "RMSE": rmse,
                "PICP": picp,
                "CI_Width": ci_width,
                "gamma_post": gamma_post,
                "eta_mu_post": eta_mu_post,
                "eta_sd_post": eta_sd_post,
                "m_mean": m_mean,
                "m_var": m_var,
                "beta_alpha": alpha_m,
                "beta_beta": beta_m,
            }
        )

        for t, y, med, low, up in zip(t_full, y_full, pred_median, pred_lower, pred_upper):
            prediction_rows.append(
                {
                    "Sample": val_sample,
                    "Time": float(t),
                    "Observed": float(y),
                    "Predicted_Median": float(med),
                    "Predicted_Lower": float(low),
                    "Predicted_Upper": float(up),
                }
            )

        trace_base.to_netcdf(pred_dir / f"trace_{val_sample}.nc")
        trace_cond.to_netcdf(pred_dir / f"cond_trace_{val_sample}.nc")

    summary_df = pd.DataFrame(summary_rows)
    pred_df = pd.DataFrame(prediction_rows)
    summary_csv = output_dir / "logo_cv_results.csv"
    pred_csv = output_dir / "logo_cv_predictions.csv"
    summary_md = output_dir / "logo_cv_summary.md"

    summary_df.to_csv(summary_csv, index=False)
    pred_df.to_csv(pred_csv, index=False)
    summary_md.write_text(
        "\n".join(
            [
                "# LOGO Cross-Validation",
                "",
                f"- Source: `{data_path.as_posix()}`",
                f"- Output summary: `{summary_csv.as_posix()}`",
                f"- Output predictions: `{pred_csv.as_posix()}`",
                "",
                summary_df.to_markdown(index=False) if not summary_df.empty else "_No validation rows were produced._",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

