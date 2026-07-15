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


def build_model(time: np.ndarray, diameter: np.ndarray, sample_idx: np.ndarray, n_samples: int) -> pm.Model:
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
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the Bayesian base model.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/bayes/base_model.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "base_model")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    df["Sample_idx"] = pd.Categorical(df["Sample"]).codes

    time = df["Time"].to_numpy(dtype=float)
    diameter = df["Diameter"].to_numpy(dtype=float)
    sample_idx = df["Sample_idx"].to_numpy(dtype=int)
    n_samples = int(df["Sample_idx"].nunique())

    model = build_model(time, diameter, sample_idx, n_samples)
    with model:
        trace = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            target_accept=args.target_accept,
            return_inferencedata=True,
        )

    trace_path = output_dir / "trace_base_model.nc"
    trace.to_netcdf(trace_path)

    summary_df = az.summary(trace, round_to=6).reset_index().rename(columns={"index": "parameter"})
    summary_csv = output_dir / "summary_base_model.csv"
    summary_md = output_dir / "summary_base_model.md"
    summary_df.to_csv(summary_csv, index=False)
    summary_md.write_text(
        "\n".join(
            [
                "# Bayesian Base Model",
                "",
                f"- Source: `{data_path.as_posix()}`",
                f"- Trace: `{trace_path.as_posix()}`",
                f"- Draws: {args.draws}",
                f"- Tune: {args.tune}",
                f"- Chains: {args.chains}",
                "",
                summary_df.to_markdown(index=False),
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

