from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent, here.parent, here.parent.parent]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the notebook's alpha Bayesian model.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=3000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.99)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "alpha_model")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    df["Sample_idx"] = pd.Categorical(df["Sample"]).codes
    time = df["Time"].to_numpy(dtype=float)
    diameter = df["Diameter"].to_numpy(dtype=float)
    sample_idx = df["Sample_idx"].to_numpy(dtype=int)
    n_samples = int(df["Sample_idx"].nunique())

    with pm.Model() as model:
        gamma = pm.Normal("gamma", mu=0.2, sigma=0.2)
        eta_mu = pm.Normal("eta_mu", mu=1.0, sigma=1.0)
        eta_sd = pm.Normal("eta_sd", mu=1.0, sigma=1.0)
        sigma_0 = pm.Normal("sigma_0", mu=1.0, sigma=1.0)
        alpha = pm.Normal("alpha", mu=0.5, sigma=1.0)
        rho1 = pm.Normal("rho1", mu=0.270, sigma=0.475)
        rho2 = pm.Normal("rho2", mu=0.126, sigma=0.345)
        m = pm.Beta("m", alpha=2, beta=2, shape=n_samples)
        eta = pm.Normal("eta", mu=eta_mu, sigma=eta_sd, shape=n_samples)

        def vb_func(t, eta_param, gamma_param, m_param):
            return (eta_param / gamma_param) ** (1 / (1 - m_param)) * (
                1 - pm.math.exp(-gamma_param * (1 - m_param) * t)
            ) ** (1 / (1 - m_param))

        mu = vb_func(time, eta[sample_idx], gamma, m[sample_idx])
        sigma = sigma_0 + alpha * time
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=diameter)
        trace = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            target_accept=args.target_accept,
            return_inferencedata=True,
        )

    trace_path = output_dir / "trace_alpha_model.nc"
    trace.to_netcdf(trace_path)
    summary_df = az.summary(trace).reset_index()
    summary_csv = output_dir / "summary_alpha_model.csv"
    summary_df.to_csv(summary_csv, index=False)
    summary_md = output_dir / "summary_alpha_model.md"
    summary_md.write_text(
        "\n".join(
            [
                "# Bayesian Alpha Model",
                "",
                f"- Source: `{data_path.as_posix()}`",
                f"- Trace: `{trace_path.as_posix()}`",
                "",
                summary_df.to_markdown(index=False),
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

