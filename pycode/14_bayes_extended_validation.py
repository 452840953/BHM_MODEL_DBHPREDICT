from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.metrics import mean_squared_error, r2_score


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent, here.parent, here.parent.parent]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def calculate_weighted_r2(y_true, y_pred, upper, lower, cap=10.0):
    weights = np.minimum(upper - lower, cap) + 1e-6
    errors = (y_true - y_pred) ** 2
    wmse = np.sum(errors / weights) / len(y_true)
    var_y = np.var(y_true)
    return 1 - wmse / var_y


def calculate_picp(y_true, lower, upper):
    covered = (y_true >= lower) & (y_true <= upper)
    return np.sum(covered) / len(y_true)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replicate notebook extended validation plots.")
    parser.add_argument("--results", type=Path, default=Path("all_extended_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    results_path = args.results if args.results.is_absolute() else root / args.results
    if not results_path.exists():
        raise FileNotFoundError(f"Extended results file not found: {results_path}")

    output_dir = args.output_dir or (root / "code_publish" / "output" / "bayes" / "extended_validation")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    df["Sample_idx"] = pd.Categorical(df["Sample"]).codes
    all_extended_results = pd.read_csv(results_path)

    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(4, 4, figsize=(22, 18))
    axes = axes.flatten()
    summary_rows = []

    for i, res in all_extended_results.iterrows():
        val_sample = res["Sample"]
        val_df = df[df["Sample"] == val_sample].sort_values(by="Time")
        t_obs = val_df["Time"].values
        y_obs = val_df["Diameter"].values
        split_idx = len(t_obs) // 2
        t_half = t_obs[:split_idx]
        y_half = y_obs[:split_idx]
        t_rest = t_obs[split_idx:]
        y_rest = y_obs[split_idx:]

        t_ext = np.array(ast.literal_eval(res["t_extended"]))
        median = np.array(ast.literal_eval(res["Median"]))
        lower = np.array(ast.literal_eval(res["Lower"]))
        upper = np.array(ast.literal_eval(res["Upper"]))
        pred_func = interp1d(t_ext, median, kind="linear", fill_value="extrapolate")
        lower_func = interp1d(t_ext, lower, kind="linear", fill_value="extrapolate")
        upper_func = interp1d(t_ext, upper, kind="linear", fill_value="extrapolate")

        pred_on_val = pred_func(t_rest)
        lower_on_val = lower_func(t_rest)
        upper_on_val = upper_func(t_rest)
        r2_val = r2_score(y_rest, pred_on_val)
        rmse_val = np.sqrt(mean_squared_error(y_rest, pred_on_val))
        weighted_r2_val = calculate_weighted_r2(y_rest, pred_on_val, upper_on_val, lower_on_val)
        picp_val = calculate_picp(y_rest, lower_on_val, upper_on_val)

        summary_rows.append(
            {
                "Sample": val_sample,
                "R2": r2_val,
                "RMSE": rmse_val,
                "weighted_R2": weighted_r2_val,
                "PICP": picp_val,
            }
        )

        ax = axes[i]
        ax.scatter(t_half, y_half, color="dodgerblue", marker="o", label="Training (Half)", s=130)
        ax.scatter(t_rest, y_rest, color="limegreen", marker="o", label="Validation (Rest)", s=130)
        ax.plot(t_ext, median, color="navy", linestyle="-", linewidth=2, label="Predicted Median")
        ax.fill_between(t_ext, lower, upper, color="skyblue", alpha=0.3)
        ax.axvline(t_half[-1], color="gray", linestyle="--", linewidth=1, label="Split Point")
        ax.set_title(f"Tree: {val_sample}\nweighted R2={weighted_r2_val:.2f}, RMSE={rmse_val:.2f}, PICP={picp_val:.2f}")
        ax.set_xlabel("Time (years)")
        ax.set_ylabel("Diameter (mm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    for ax in axes[len(all_extended_results):]:
        ax.axis("off")

    fig.tight_layout()
    plot_path = output_dir / "extended_validation_grid.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "extended_validation_summary.csv"
    summary_df.to_csv(summary_csv, index=False)


if __name__ == "__main__":
    main()

