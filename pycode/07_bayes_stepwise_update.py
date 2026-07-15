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


def estimate_beta_params(mean: float, var: float) -> tuple[float, float]:
    mean = float(np.clip(mean, 1e-6, 1 - 1e-6))
    var = float(max(var, 1e-8))
    alpha = ((1 - mean) / var - 1 / mean) * mean**2
    beta = alpha * (1 / mean - 1)
    alpha = float(max(alpha, 1e-3))
    beta = float(max(beta, 1e-3))
    return alpha, beta


def fit_step_model(train_df: pd.DataFrame, prev_priors: dict | None, draws: int, tune: int, chains: int):
    train_df = train_df.copy()
    train_df["Sample_idx"] = pd.Categorical(train_df["Sample"]).codes
    time = train_df["Time"].to_numpy(dtype=float)
    diameter = train_df["Diameter"].to_numpy(dtype=float)
    sample_idx = train_df["Sample_idx"].to_numpy(dtype=int)
    n_samples = int(train_df["Sample_idx"].nunique())

    with pm.Model() as model:
        if prev_priors is None:
            gamma = pm.HalfNormal("gamma", sigma=0.2)
            eta_mu = pm.HalfNormal("eta_mu", sigma=1.0)
            m_mu = pm.Normal("m_mu", mu=0.5, sigma=0.5)
        else:
            gamma = pm.Normal("gamma", mu=prev_priors["gamma"], sigma=0.05)
            eta_mu = pm.Normal("eta_mu", mu=prev_priors["eta_mu"], sigma=0.05)
            m_mu = pm.Normal("m_mu", mu=prev_priors["m_mu"], sigma=0.05)

        eta_sd = pm.HalfNormal("eta_sd", sigma=1.0)
        eta = pm.Normal("eta", mu=eta_mu, sigma=eta_sd, shape=n_samples)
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
            target_accept=0.95,
            return_inferencedata=True,
        )
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stepwise Bayesian updates over tree prefixes.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--max-trees", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/bayes/stepwise_update.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "stepwise_update")
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    all_samples = df["Sample"].drop_duplicates().tolist()
    if args.max_trees is not None:
        all_samples = all_samples[: args.max_trees]

    summary_rows = []
    prev_priors = None

    for i in range(1, len(all_samples) + 1):
        used_samples = all_samples[:i]
        sub_df = df[df["Sample"].isin(used_samples)].copy()
        trace = fit_step_model(sub_df, prev_priors, args.draws, args.tune, args.chains)
        posterior = trace.posterior.stack(draws=("chain", "draw"))

        summary_df = az.summary(trace, round_to=6).reset_index().rename(columns={"index": "parameter"})
        trace_path = trace_dir / f"trace_tree_{i}.nc"
        trace.to_netcdf(trace_path)

        summary_rows.append(
            {
                "num_trees": i,
                "trace_file": trace_path.name,
                "gamma": float(posterior["gamma"].mean().item()) if "gamma" in posterior else float("nan"),
                "eta_mu": float(posterior["eta_mu"].mean().item()) if "eta_mu" in posterior else float("nan"),
                "m_mu": float(posterior["m_mu"].mean().item()) if "m_mu" in posterior else float("nan"),
                "sigma": float(posterior["sigma"].mean().item()) if "sigma" in posterior else float("nan"),
                "summary_rows": int(len(summary_df)),
            }
        )

        prev_priors = {
            "gamma": float(posterior["gamma"].mean().item()),
            "eta_mu": float(posterior["eta_mu"].mean().item()),
            "m_mu": float(posterior["m_mu"].mean().item()),
        }

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "stepwise_update_results.csv"
    summary_md = output_dir / "stepwise_update_summary.md"
    summary_df.to_csv(summary_csv, index=False)
    summary_md.write_text(
        "\n".join(
            [
                "# Stepwise Bayesian Update",
                "",
                f"- Source: `{data_path.as_posix()}`",
                f"- Output summary: `{summary_csv.as_posix()}`",
                "",
                summary_df.to_markdown(index=False) if not summary_df.empty else "_No rows were produced._",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

