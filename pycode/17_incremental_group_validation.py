from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import matplotlib
import numpy as np
import pandas as pd
import pymc as pm

from legacy_utils import classify_tree_age_by_sample, estimate_beta_params, resolve_project_root, vb_func_pm

matplotlib.use("Agg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the old groupwise Bayesian incremental validation.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=3000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.99)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/bayes/incremental_group.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "incremental_group")
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    df["AgeGroup"] = df["Sample"].apply(classify_tree_age_by_sample)

    group_order = ["Young", "Middle", "Old"]
    group_to_samples = {group: df[df["AgeGroup"] == group]["Sample"].drop_duplicates().tolist() for group in group_order}

    full_trace_summary: list[dict] = []
    prev_priors: dict | None = None

    for group_name in group_order:
        used_samples = group_to_samples[group_name]
        sub_df = df[df["Sample"].isin(used_samples)].copy()
        sub_df["Sample_idx"] = pd.Categorical(sub_df["Sample"]).codes

        time = sub_df["Time"].to_numpy(dtype=float)
        diameter = sub_df["Diameter"].to_numpy(dtype=float)
        sample_idx = sub_df["Sample_idx"].to_numpy(dtype=int)
        n_samples = int(sub_df["Sample_idx"].nunique())

        with pm.Model() as model:
            if prev_priors is None:
                gamma = pm.HalfNormal("gamma", sigma=0.2)
                eta_mu = pm.HalfNormal("eta_mu", sigma=1.0)
                eta_sd = pm.HalfNormal("eta_sd", sigma=1.0)
                sigma_0 = pm.HalfNormal("sigma_0", sigma=1.0)
                alpha = pm.HalfNormal("alpha", sigma=1.0)
                rho1 = pm.Normal("rho1", mu=0.243, sigma=0.413)
                rho2 = pm.Normal("rho2", mu=-0.073, sigma=0.250)
                m = pm.Beta("m", alpha=2, beta=2, shape=n_samples)
            else:
                gamma = pm.Normal("gamma", mu=prev_priors["gamma"], sigma=0.2)
                eta_mu = pm.Normal("eta_mu", mu=prev_priors["eta_mu"], sigma=1.0)
                eta_sd = pm.Normal("eta_sd", mu=prev_priors["eta_sd"], sigma=1.0)
                sigma_0 = pm.Normal("sigma_0", mu=prev_priors["sigma_0"], sigma=1.0)
                alpha = pm.Normal("alpha", mu=prev_priors["alpha"], sigma=1.0)
                rho1 = pm.Normal("rho1", mu=prev_priors["rho1"], sigma=0.191)
                rho2 = pm.Normal("rho2", mu=prev_priors["rho2"], sigma=0.248)
                m = pm.Beta("m", alpha=prev_priors["alpha_m"], beta=prev_priors["beta_m"], shape=n_samples)

            eta = pm.Normal("eta", mu=eta_mu, sigma=eta_sd, shape=n_samples)
            mu = vb_func_pm(time, eta[sample_idx], gamma, m[sample_idx])
            sigma = sigma_0 + alpha * time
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
                draws=args.draws,
                tune=args.tune,
                chains=args.chains,
                target_accept=args.target_accept,
                return_inferencedata=True,
            )

        summary_df = az.summary(trace, round_to=6).reset_index().rename(columns={"index": "parameter"})
        trace_path = trace_dir / f"trace_group_{group_name.lower()}.nc"
        summary_path = output_dir / f"summary_group_{group_name.lower()}.csv"
        trace.to_netcdf(trace_path)
        summary_df.to_csv(summary_path, index=False)

        posterior = trace.posterior.stack(draws=("chain", "draw"))
        m_samples = posterior["m"].values.flatten()
        mean_m = float(np.mean(m_samples))
        var_m = float(np.var(m_samples))
        alpha_m, beta_m = estimate_beta_params(mean_m, var_m)

        full_trace_summary.append(
            {
                "group": group_name,
                "trace_file": trace_path.name,
                "posterior_summary": summary_df.to_dict(orient="records"),
            }
        )

        prev_priors = {
            "gamma": float(posterior["gamma"].mean().item()),
            "eta_mu": float(posterior["eta_mu"].mean().item()),
            "eta_sd": float(posterior["eta_sd"].mean().item()),
            "sigma_0": float(posterior["sigma_0"].mean().item()),
            "alpha": float(posterior["alpha"].mean().item()),
            "rho1": float(posterior["rho1"].mean().item()),
            "rho2": float(posterior["rho2"].mean().item()),
            "alpha_m": alpha_m,
            "beta_m": beta_m,
        }

    (output_dir / "full_posterior_trace_by_group.json").write_text(json.dumps(full_trace_summary, indent=2), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "group": row["group"],
                "trace_file": row["trace_file"],
                "summary_rows": len(row["posterior_summary"]),
            }
            for row in full_trace_summary
        ]
    ).to_csv(output_dir / "incremental_group_summary.csv", index=False)


if __name__ == "__main__":
    main()

