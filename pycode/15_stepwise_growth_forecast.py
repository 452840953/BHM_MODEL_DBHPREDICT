from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import matplotlib
import numpy as np
import pandas as pd
import pymc as pm
from sklearn.metrics import mean_squared_error, r2_score

from legacy_utils import estimate_beta_params, resolve_project_root, vb_func_pm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def calculate_weighted_r2(y_true, y_pred, upper, lower):
    weights = (upper - lower) + 1e-6
    errors = (y_true - y_pred) ** 2
    wmse = np.sum(errors / weights) / len(y_true)
    var_y = np.var(y_true)
    return float(1 - wmse / var_y) if var_y > 0 else float("nan")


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
        m = pm.Beta("m", alpha=2, beta=2, shape=n_samples)
        mu = vb_func_pm(time, eta[sample_idx], gamma, m[sample_idx])
        sigma_0 = pm.HalfNormal("sigma_0", sigma=1.0)
        alpha = pm.HalfNormal("alpha", sigma=1.0)
        sigma = sigma_0 + alpha * time
        rho1 = pm.Normal("rho1", mu=0.243, sigma=0.413)
        rho2 = pm.Normal("rho2", mu=-0.073, sigma=0.250)
        mu_ar2 = pm.Deterministic(
            "mu_ar2",
            pm.math.concatenate(
                [
                    mu[:2],
                    mu[2:] + rho1 * (diameter[1:-1] - mu[1:-1]) + rho2 * (diameter[:-2] - mu[:-2]),
                ]
            ),
        )
        pm.Normal("y_obs", mu=mu_ar2, sigma=sigma, observed=diameter)
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            return_inferencedata=True,
        )
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the notebook stepwise forecast and 25-year extrapolation.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=3000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.99)
    parser.add_argument("--forecast-horizon", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/bayes/stepwise_forecast.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "stepwise_forecast")
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    unique_samples = df["Sample"].drop_duplicates().tolist()

    full_trace_summary: list[dict] = []
    stepwise_results: list[dict] = []
    all_extended_results: list[dict] = []

    for val_sample in unique_samples:
        train_df = df[df["Sample"] != val_sample].copy()
        val_df = df[df["Sample"] == val_sample].copy().sort_values(by="Time").reset_index(drop=True)
        if len(val_df) < 4 or len(train_df) < 4:
            continue

        t_obs = val_df["Time"].to_numpy(dtype=float)
        y_obs = val_df["Diameter"].to_numpy(dtype=float)

        trace_base = fit_base_model(train_df, args.draws, args.tune, args.chains, args.target_accept)
        trace_base_path = trace_dir / f"base_trace_{val_sample}.nc"
        trace_base.to_netcdf(trace_base_path)

        posterior = trace_base.posterior.stack(draws=("chain", "draw"))
        gamma_post = float(posterior["gamma"].mean().item())
        eta_mu_post = float(posterior["eta_mu"].mean().item())
        eta_sd_post = float(posterior["eta_sd"].mean().item())
        sigma_0_mean = float(posterior["sigma_0"].mean().item())
        alpha_mean = float(posterior["alpha"].mean().item())

        m_samples = posterior["m"].values.flatten()
        mean_m = float(np.mean(m_samples))
        var_m = float(np.var(m_samples))
        alpha_m, beta_m = estimate_beta_params(mean_m, var_m)

        split_idx = len(t_obs) // 2
        current_t = t_obs[:split_idx].copy()
        current_y = y_obs[:split_idx].copy()
        preds_stepwise: list[float] = []
        actuals_stepwise: list[float] = []
        pred_lower_list: list[float] = []
        pred_upper_list: list[float] = []

        final_trace_cond = None
        final_post_cond = None
        final_step_idx = None

        for step_idx in range(split_idx, len(t_obs)):
            next_t = float(t_obs[step_idx])
            next_y = float(y_obs[step_idx])

            with pm.Model() as cond_model:
                gamma_post_mean = float(posterior["gamma"].mean().item())
                gamma_post_sd = float(posterior["gamma"].std().item())
                gamma_new = pm.Normal("gamma_new", mu=gamma_post_mean, sigma=max(gamma_post_sd, 1e-6))
                eta_new = pm.Normal("eta_new", mu=eta_mu_post, sigma=max(eta_sd_post, 1e-6))
                m_new = pm.Beta("m_new", alpha=alpha_m, beta=beta_m)
                mu = vb_func_pm(current_t, eta_new, gamma_new, m_new)
                sigma_0 = pm.HalfNormal("sigma_0", sigma=1.0)
                alpha = pm.HalfNormal("alpha", sigma=1.0)
                sigma = sigma_0 + alpha * current_t
                rho1 = pm.Normal("rho1", mu=0.243, sigma=0.413)
                rho2 = pm.Normal("rho2", mu=-0.073, sigma=0.250)
                mu_ar2 = pm.Deterministic(
                    "mu_ar2",
                    pm.math.concatenate(
                        [
                            mu[:2],
                            mu[2:] + rho1 * (current_y[1:-1] - mu[1:-1]) + rho2 * (current_y[:-2] - mu[:-2]),
                        ]
                    ),
                )
                pm.Normal("y_obs_half", mu=mu_ar2, sigma=sigma, observed=current_y)
                trace_cond = pm.sample(
                    draws=args.draws,
                    tune=args.tune,
                    chains=args.chains,
                    target_accept=args.target_accept,
                    return_inferencedata=True,
                )

            summary_df = az.summary(trace_cond, round_to=6).reset_index().rename(columns={"index": "parameter"})
            summary_df.to_csv(output_dir / f"summary_{val_sample}_step{step_idx}.csv", index=False)

            if step_idx == len(t_obs) - 1:
                final_step_trace_path = trace_dir / f"{val_sample}_final_step.nc"
                trace_cond.to_netcdf(final_step_trace_path)
                final_trace_cond = trace_cond
                final_post_cond = trace_cond.posterior.stack(draws=("chain", "draw"))
                final_step_idx = step_idx

            post_cond = trace_cond.posterior.stack(draws=("chain", "draw"))
            eta_samples = post_cond["eta_new"].values.flatten()
            m_step_samples = post_cond["m_new"].values.flatten()

            pred_next = (
                (eta_samples / gamma_post) ** (1 / (1 - m_step_samples))
                * (1 - np.exp(-gamma_post * (1 - m_step_samples) * next_t)) ** (1 / (1 - m_step_samples))
            )
            pred_median = float(np.median(pred_next))
            preds_stepwise.append(pred_median)
            actuals_stepwise.append(next_y)
            pred_lower_list.append(float(np.percentile(pred_next, 2.5)))
            pred_upper_list.append(float(np.percentile(pred_next, 97.5)))

            t_for_pred = np.linspace(0, next_t + 1, 50)
            pred_curves = [
                (eta_i / gamma_post) ** (1 / (1 - m_i))
                * (1 - np.exp(-gamma_post * (1 - m_i) * t_for_pred)) ** (1 / (1 - m_i))
                for eta_i, m_i in zip(eta_samples, m_step_samples)
            ]
            pred_curves = np.asarray(pred_curves)
            pred_median_curve = np.median(pred_curves, axis=0)
            pred_lower = np.percentile(pred_curves, 2.5, axis=0)
            pred_upper = np.percentile(pred_curves, 97.5, axis=0)

            plt.figure(figsize=(7, 4))
            plt.scatter(current_t, current_y, color="dodgerblue", s=30, label="Training Data (up to now)")
            plt.scatter(
                t_obs[split_idx : step_idx + 1],
                y_obs[split_idx : step_idx + 1],
                color="limegreen",
                marker="x",
                s=30,
                label="Validation Data (predicted)",
            )
            plt.plot(t_for_pred, pred_median_curve, color="navy", label="Predicted Median")
            plt.fill_between(t_for_pred, pred_lower, pred_upper, color="skyblue", alpha=0.3)
            plt.axvline(current_t[-1], color="gray", linestyle="--", linewidth=1, label="Split Point")
            plt.title(f"Tree {val_sample} - Step {step_idx}")
            plt.xlabel("Time (years)")
            plt.ylabel("Diameter (mm)")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / f"Tree{val_sample}-Step{step_idx}.png", dpi=300, bbox_inches="tight")
            plt.close()

            current_t = np.append(current_t, next_t)
            current_y = np.append(current_y, next_y)

        r2_stepwise = float(r2_score(actuals_stepwise, preds_stepwise)) if len(actuals_stepwise) > 1 else float("nan")
        rmse_stepwise = float(np.sqrt(mean_squared_error(actuals_stepwise, preds_stepwise))) if actuals_stepwise else float("nan")
        weighted_r2_stepwise = calculate_weighted_r2(
            np.array(actuals_stepwise),
            np.array(preds_stepwise),
            np.array(pred_upper_list),
            np.array(pred_lower_list),
        )

        stepwise_results.append(
            {
                "Sample": val_sample,
                "R2_stepwise": r2_stepwise,
                "RMSE_stepwise": rmse_stepwise,
                "Weighted_R2_stepwise": weighted_r2_stepwise,
            }
        )

        t_extended = np.linspace(0, args.forecast_horizon, args.forecast_horizon)
        final_eta_samples = final_post_cond["eta_new"].values.flatten() if final_post_cond is not None else np.array([])
        final_m_samples = final_post_cond["m_new"].values.flatten() if final_post_cond is not None else np.array([])

        if final_eta_samples.size > 0 and final_m_samples.size > 0:
            extended_preds = []
            for eta_i, m_i in zip(final_eta_samples, final_m_samples):
                pred_ext = (
                    (eta_i / gamma_post) ** (1 / (1 - m_i))
                    * (1 - np.exp(-gamma_post * (1 - m_i) * t_extended)) ** (1 / (1 - m_i))
                )
                extended_preds.append(pred_ext)
            extended_preds = np.asarray(extended_preds)
            extended_median = np.median(extended_preds, axis=0)
            extended_lower = np.percentile(extended_preds, 2.5, axis=0)
            extended_upper = np.percentile(extended_preds, 97.5, axis=0)
        else:
            extended_median = np.full_like(t_extended, np.nan, dtype=float)
            extended_lower = np.full_like(t_extended, np.nan, dtype=float)
            extended_upper = np.full_like(t_extended, np.nan, dtype=float)

        all_extended_results.append(
            {
                "Sample": val_sample,
                "t_extended": t_extended.tolist(),
                "Median": extended_median.tolist(),
                "Lower": extended_lower.tolist(),
                "Upper": extended_upper.tolist(),
                "Gamma_post": gamma_post,
                "Sigma_0_mean": sigma_0_mean,
                "Alpha_mean": alpha_mean,
                "Eta_samples": final_eta_samples.tolist(),
                "M_samples": final_m_samples.tolist(),
                "Rho1_samples": final_post_cond["rho1"].values.tolist() if final_post_cond is not None else [],
                "Rho2_samples": final_post_cond["rho2"].values.tolist() if final_post_cond is not None else [],
                "Sigma0_samples": final_post_cond["sigma_0"].values.tolist() if final_post_cond is not None else [],
                "Alpha_samples": final_post_cond["alpha"].values.tolist() if final_post_cond is not None else [],
            }
        )

        plt.figure(figsize=(8, 5))
        plt.scatter(t_obs, y_obs, color="black", s=30, label="Observed Data")
        plt.plot(t_obs[split_idx:], preds_stepwise, color="limegreen", linestyle="--", linewidth=2, label="Stepwise Prediction")
        plt.plot(t_extended, extended_median, color="navy", linestyle="-", linewidth=2, label="Extrapolated Prediction")
        plt.fill_between(t_extended, extended_lower, extended_upper, color="skyblue", alpha=0.3, label="95% CI (Extrapolated)")
        plt.axvline(t_obs[split_idx - 1], color="gray", linestyle="--", linewidth=1, label="Split Point (Start of Stepwise)")
        plt.title(f"Tree {val_sample} - Stepwise + Extrapolation to {args.forecast_horizon} Years")
        plt.xlabel("Time (years)")
        plt.ylabel("Diameter (mm)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"Tree{val_sample}for25.png", dpi=300, bbox_inches="tight")
        plt.close()

        full_trace_summary.append(
            {
                "Sample": val_sample,
                "trace_base": trace_base_path.name,
                "trace_final_step": f"{val_sample}_final_step.nc" if final_trace_cond is not None else None,
                "base_posterior_summary": az.summary(trace_base, round_to=6).reset_index().rename(columns={"index": "parameter"}).to_dict(
                    orient="records"
                ),
                "final_step_posterior_summary": (
                    az.summary(final_trace_cond, round_to=6).reset_index().rename(columns={"index": "parameter"}).to_dict(orient="records")
                    if final_trace_cond is not None
                    else []
                ),
            }
        )

        if final_step_idx is not None:
            summary_path = output_dir / f"summary_{val_sample}.csv"
            pd.DataFrame(
                [
                    {
                        "Sample": val_sample,
                        "Gamma_post": gamma_post,
                        "Eta_mu_post": eta_mu_post,
                        "Eta_sd_post": eta_sd_post,
                        "Sigma_0_mean": sigma_0_mean,
                        "Alpha_mean": alpha_mean,
                        "m_mean": mean_m,
                        "m_var": var_m,
                        "beta_alpha": alpha_m,
                        "beta_beta": beta_m,
                        "R2_stepwise": r2_stepwise,
                        "RMSE_stepwise": rmse_stepwise,
                        "Weighted_R2_stepwise": weighted_r2_stepwise,
                    }
                ]
            ).to_csv(summary_path, index=False)

    pd.DataFrame(stepwise_results).to_csv(output_dir / "stepwise_prediction_results.csv", index=False)
    pd.DataFrame(all_extended_results).to_csv(output_dir / "all_extended_results.csv", index=False)
    (output_dir / "full_posterior_trace_by_tree.json").write_text(json.dumps(full_trace_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

