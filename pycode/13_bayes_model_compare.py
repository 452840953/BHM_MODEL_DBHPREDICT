from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent, here.parent, here.parent.parent]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def von_bertalanffy_bayes(t, eta, gamma, m):
    return (eta / gamma) ** (1 / (1 - m)) * (1 - np.exp(-gamma * (1 - m) * t)) ** (1 / (1 - m))


def resolve_grow_result_path(root: Path) -> Path:
    candidates = [
        root / "code_publish" / "output" / "grow_result.csv",
        root / "grow_result.csv",
        root / "oldcode" / "2030" / "grow_result.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate grow_result.csv for deterministic fixed-effect R2 values")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replicate notebook full/init/alpha model comparison plots.")
    parser.add_argument(
        "--full-trace",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/bayes_models/full/trace_full_model.nc"),
    )
    parser.add_argument(
        "--init-trace",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/bayes_models/init/trace_full_model.nc"),
    )
    parser.add_argument(
        "--alpha-trace",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/bayes_models/alpha/trace_full_model.nc"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    deterministic_path = root / "code_publish" / "output" / "tree_vonbertalanffy" / "von_bertalanffy_fit_params.csv"
    grow_result_path = resolve_grow_result_path(root)
    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "model_compare")
    output_dir.mkdir(parents=True, exist_ok=True)

    traces = {}
    for name, raw_path in [("Full", args.full_trace), ("Init", args.init_trace), ("Alpha", args.alpha_trace)]:
        trace_path = raw_path if raw_path.is_absolute() else root / raw_path
        if trace_path.exists():
            traces[name] = az.from_netcdf(trace_path)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    deterministic_df = pd.read_csv(deterministic_path) if deterministic_path.exists() else pd.DataFrame()
    fixed_effect_df = pd.read_csv(grow_result_path)
    fixed_effect_df = fixed_effect_df.loc[fixed_effect_df["Model"] == "vonBertalanffy"].copy()
    df["Sample_idx"] = pd.Categorical(df["Sample"]).codes
    sample_idx_original = np.unique(df["Sample_idx"].values)
    sample_map = {
        "Sample_0": "EB2-1", "Sample_1": "EB2-10", "Sample_2": "EB2-12", "Sample_3": "EB2-13",
        "Sample_4": "EB2-14", "Sample_5": "EB2-15", "Sample_6": "EB2-16", "Sample_7": "EB2-17",
        "Sample_8": "EB2-2", "Sample_9": "EB2-3", "Sample_10": "EB2-4", "Sample_11": "EB2-5",
        "Sample_12": "EB2-6", "Sample_13": "EB2-7", "Sample_14": "EB2-8", "Sample_15": "EB2-9",
    }
    sorted_eb2_labels = sorted(sample_map.values(), key=lambda x: int(x.split("-")[1]))
    sorted_sample_idx = [int(k.split("_")[1]) for k, v in sample_map.items() if v in sorted_eb2_labels]

    n_draws = 300
    posterior_samples = {}
    for model_name, trace in traces.items():
        posterior = trace.posterior
        posterior_samples[model_name] = {
            "eta": posterior["eta"].stack(sample=("chain", "draw")).values[:, :n_draws],
            "m": posterior["m"].stack(sample=("chain", "draw")).values[:, :n_draws],
            "gamma": posterior["gamma"].stack(sample=("chain", "draw")).values[:n_draws],
        }

    n_cols = 4
    n_rows = int(np.ceil(len(sample_idx_original) / n_cols))
    plt.rcParams.update({"axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(15.8, 13.6), sharey=False)
    axs = np.array(axs).flatten()
    r2_results = []

    for i, sid in enumerate(sample_idx_original):
        data_i = df[df["Sample_idx"] == sid]
        t = data_i["Time"].values
        y = data_i["Diameter"].values
        y_mean = np.mean(y)

        bayesian_preds = {}
        bayesian_r2 = {}
        for model_name, samples in posterior_samples.items():
            preds = []
            for j in range(n_draws):
                eta = samples["eta"][sid, j]
                m = samples["m"][sid, j]
                gamma = samples["gamma"][j]
                preds.append(von_bertalanffy_bayes(t, eta, gamma, m))
            preds = np.asarray(preds)
            pred_median = np.median(preds, axis=0)
            lower = np.percentile(preds, 2.5, axis=0)
            upper = np.percentile(preds, 97.5, axis=0)
            bayesian_preds[model_name] = {"median": pred_median, "lower": lower, "upper": upper}
            bayesian_r2[model_name] = 1 - np.sum((y - pred_median) ** 2) / np.sum((y - y_mean) ** 2)

        sample_name = sample_map[f"Sample_{sid}"]
        det_row = deterministic_df.loc[deterministic_df["Sample"] == sample_name] if not deterministic_df.empty else pd.DataFrame()
        fixed_row = fixed_effect_df.loc[fixed_effect_df["Sample"] == sample_name]
        if not det_row.empty:
            det_eta = float(det_row["eta"].iloc[0])
            det_gamma = float(det_row["gamma"].iloc[0])
            det_m = float(det_row["m"].iloc[0])
            y_fit = von_bertalanffy_bayes(t, det_eta, det_gamma, det_m)
            if not fixed_row.empty:
                r2_det = float(fixed_row["R2"].iloc[0])
            else:
                r2_det = float(det_row["R2"].iloc[0]) if "R2" in det_row.columns else 1 - np.sum((y - y_fit) ** 2) / np.sum((y - y_mean) ** 2)
        else:
            y_fit = None
            r2_det = np.nan

        r2_results.append(
            {
                "Sample": sample_name,
                "R2_Full": bayesian_r2.get("Full", np.nan),
                "R2_Init": bayesian_r2.get("Init", np.nan),
                "R2_Alpha": bayesian_r2.get("Alpha", np.nan),
                "R2_Deterministic": r2_det,
            }
        )

        ax = axs[i]
        ax.scatter(t, y, label="Observed", alpha=0.82, marker="o", s=16, color="black", linewidths=0)
        colors = ["#1f77b4", "#2ca02c", "#9467bd"]
        labels = ["Full", "Init", "Alpha"]
        for idx, model_name in enumerate(traces.keys()):
            if model_name in bayesian_preds:
                pred_data = bayesian_preds[model_name]
                ax.plot(t, pred_data["median"], color=colors[idx], linewidth=1.6, label=labels[idx])
                ax.fill_between(t, pred_data["lower"], pred_data["upper"], color=colors[idx], alpha=0.12)
        if y_fit is not None:
            ax.plot(t, y_fit, color="#d62728", linestyle="--", linewidth=1.4, label="R_Deterministic")
        ax.set_title(
            (
                f"{sample_name}\n"
                f"R_Full={bayesian_r2.get('Full', np.nan):.3f}, "
                f"R_Init={bayesian_r2.get('Init', np.nan):.3f}, "
                f"R_Alpha={bayesian_r2.get('Alpha', np.nan):.3f}, "
                f"R_Det={r2_det:.3f}"
            )
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("Diameter")
        ax.grid(alpha=0.16, linewidth=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=6, loc="upper left", frameon=False, ncol=2)

    for j in range(i + 1, len(axs)):
        axs[j].axis("off")
    fig.tight_layout()
    fig.suptitle(r"Comparison of Bayesian and fixed-effect von Bertalanffy fits", fontsize=16, y=1.01)
    plot_path = output_dir / "von_bertalanffy_fits.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "von_bertalanffy_fits.pdf", format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    r2_df = pd.DataFrame(r2_results)
    r2_csv = output_dir / "r2_bayes_vs_deterministic_multiple.csv"
    r2_df.to_csv(r2_csv, index=False)


if __name__ == "__main__":
    main()

