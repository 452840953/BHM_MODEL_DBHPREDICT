from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from legacy_utils import classify_tree_age_by_sample, resolve_project_root


def parse_array(value: str) -> np.ndarray:
    return np.asarray(ast.literal_eval(value), dtype=float)


def vb_curve(times: np.ndarray, eta_samples: np.ndarray, gamma: float, m_samples: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    eta_samples = np.asarray(eta_samples, dtype=float).reshape(-1, 1)
    m_samples = np.asarray(m_samples, dtype=float).reshape(-1, 1)
    return (eta_samples / gamma) ** (1.0 / (1.0 - m_samples)) * (
        1.0 - np.exp(-gamma * (1.0 - m_samples) * times.reshape(1, -1))
    ) ** (1.0 / (1.0 - m_samples))


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 0:
        return float("nan")
    numer = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - numer / denom)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_pred - y_true))


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, widths: np.ndarray, cap: float | None) -> float:
    if cap is None or np.isinf(cap):
        credited = widths
    else:
        credited = np.minimum(widths, cap)
    credited = credited + 1e-6
    wmse = float(np.mean(((y_true - y_pred) ** 2) / credited))
    variance = float(np.var(y_true))
    if variance <= 0:
        return float("nan")
    return float(1.0 - wmse / variance)


def coverage_from_draws(y_true: np.ndarray, draws: np.ndarray, level: float) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    lower = np.quantile(draws, alpha, axis=0)
    upper = np.quantile(draws, 1.0 - alpha, axis=0)
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower
    return float(np.mean(covered)), float(np.mean(width))


def summarize_widths(widths: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(widths)),
        "median": float(np.median(widths)),
        "min": float(np.min(widths)),
        "max": float(np.max(widths)),
    }


def build_latex_table(df: pd.DataFrame, columns: list[str], formats: dict[str, str]) -> str:
    header = " & ".join(columns) + r" \\"
    rows: list[str] = []
    for _, row in df.iterrows():
        formatted = []
        for col in columns:
            value = row[col]
            if isinstance(value, str):
                formatted.append(value)
            else:
                formatted.append(format(value, formats.get(col, ".3f")))
        rows.append(" & ".join(formatted) + r" \\")
    body = "\n".join(rows)
    return "\n".join(
        [
            r"\begin{tabular}{l" + "r" * (len(columns) - 1) + "}",
            r"\hline",
            header,
            r"\hline",
            body,
            r"\hline",
            r"\end{tabular}",
        ]
    )


def make_revision_plot(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    age_order = {"Young": 0, "Middle": 1, "Old": 2}
    plot_df = metrics_df.sort_values(["AgeGroup", "Sample"], key=lambda col: col.map(age_order) if col.name == "AgeGroup" else col)
    x = np.arange(len(plot_df))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8.5), sharex=True, constrained_layout=True)

    ax0 = axes[0]
    mean_width = plot_df["PI95_mean_width"].to_numpy(dtype=float)
    min_width = plot_df["PI95_min_width"].to_numpy(dtype=float)
    max_width = plot_df["PI95_max_width"].to_numpy(dtype=float)
    ax0.vlines(x, min_width, max_width, color="0.45", linewidth=1.2, zorder=1)
    ax0.scatter(x, mean_width, color="black", s=28, zorder=2)
    ax0.set_ylabel("95% PI width (mm)")
    ax0.set_title("(a) Validation-interval width by held-out tree", loc="left", fontsize=11)
    ax0.grid(axis="y", alpha=0.18, linewidth=0.5)

    ax1 = axes[1]
    ax1.plot(x, plot_df["Increment_RMSE"].to_numpy(dtype=float), color="black", marker="o", linewidth=1.2, label="Increment RMSE")
    ax1.plot(x, plot_df["Increment_Bias"].to_numpy(dtype=float), color="0.35", marker="^", linewidth=1.0, linestyle="--", label="Increment bias")
    ax1.axhline(0.0, color="0.70", linewidth=0.8)
    ax1.set_ylabel("Increment metric (mm)")
    ax1.set_title("(b) Increment-level forecast error by held-out tree", loc="left", fontsize=11)
    ax1.grid(axis="y", alpha=0.18, linewidth=0.5)
    ax1.legend(frameon=False, ncol=2, loc="upper right")

    labels = [f"{sample}\n{age}" for sample, age in zip(plot_df["Sample"], plot_df["AgeGroup"])]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")
    ax1.set_xlabel("Held-out tree")

    fig.savefig(output_dir / "revision_validation_metrics.png", dpi=320, bbox_inches="tight")
    fig.savefig(output_dir / "revision_validation_metrics.pdf", dpi=320, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Revision-support analysis for Figure 6 using bundled stepwise prediction assets."
    )
    parser.add_argument(
        "--extended-results",
        type=Path,
        default=Path("code_publish/output/results/2026-07-10/fig6/all_extended_results.csv"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/fig6_logo/conditional_sampling_results.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code_publish/output/revision/validation"),
    )
    args = parser.parse_args()

    root = resolve_project_root()
    results_path = args.extended_results if args.extended_results.is_absolute() else root / args.extended_results
    metrics_path = args.metrics if args.metrics.is_absolute() else root / args.metrics
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    observed_df = pd.read_csv(root / "long_data_for_tree.csv").dropna(subset=["Diameter"]).copy()
    results_df = pd.read_csv(results_path)
    metrics_df_input = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    metrics_map = (
        metrics_df_input.set_index("Sample").to_dict("index")
        if not metrics_df_input.empty and "Sample" in metrics_df_input.columns
        else {}
    )

    tree_rows: list[dict[str, float | str]] = []
    sensitivity_rows: list[dict[str, float | str]] = []
    caps: list[tuple[str, float | None]] = [("5", 5.0), ("10", 10.0), ("15", 15.0), ("20", 20.0), ("Inf", None)]
    overall_payload: dict[str, object] = {"caps": [name for name, _ in caps], "trees": []}

    for _, row in results_df.iterrows():
        sample = str(row["Sample"])
        age_group = classify_tree_age_by_sample(sample)

        tree_df = observed_df.loc[observed_df["Sample"] == sample].sort_values("Time").reset_index(drop=True)
        times = tree_df["Time"].to_numpy(dtype=float)
        observed = tree_df["Diameter"].to_numpy(dtype=float)
        split_idx = max(1, len(tree_df) // 2)
        conditioning_times = times[:split_idx]
        validation_times = times[split_idx:]
        conditioning_obs = observed[:split_idx]
        validation_obs = observed[split_idx:]
        if validation_times.size == 0:
            continue

        eta_samples = parse_array(row["Eta_samples"])
        m_samples = parse_array(row["M_samples"])
        gamma_post = float(row["Gamma_post"])

        validation_draws = vb_curve(validation_times, eta_samples, gamma_post, m_samples)
        validation_median = np.median(validation_draws, axis=0)
        validation_lower = np.quantile(validation_draws, 0.025, axis=0)
        validation_upper = np.quantile(validation_draws, 0.975, axis=0)
        validation_widths = validation_upper - validation_lower
        reported_row = metrics_map.get(sample, {})

        start_level = float(conditioning_obs[-1])
        increment_obs = np.diff(np.concatenate([[start_level], validation_obs]))
        increment_draws = np.diff(
            np.concatenate(
                [np.full((validation_draws.shape[0], 1), start_level, dtype=float), validation_draws],
                axis=1,
            ),
            axis=1,
        )
        increment_median = np.median(increment_draws, axis=0)
        increment_lower = np.quantile(increment_draws, 0.025, axis=0)
        increment_upper = np.quantile(increment_draws, 0.975, axis=0)
        increment_widths = increment_upper - increment_lower

        pi50_coverage, pi50_width = coverage_from_draws(validation_obs, validation_draws, 0.50)
        pi80_coverage, pi80_width = coverage_from_draws(validation_obs, validation_draws, 0.80)
        pi90_coverage, pi90_width = coverage_from_draws(validation_obs, validation_draws, 0.90)
        pi95_coverage, pi95_width = coverage_from_draws(validation_obs, validation_draws, 0.95)

        width_summary = summarize_widths(validation_widths)
        increment_width_summary = summarize_widths(increment_widths)

        tree_row = {
            "Sample": sample,
            "AgeGroup": age_group,
            "AgeOrder": {"Young": 0, "Middle": 1, "Old": 2}[age_group],
            "Validation_n": int(validation_obs.size),
            "Reported_R2": float(reported_row["R2"]) if "R2" in reported_row else float("nan"),
            "Reported_RMSE": float(reported_row["RMSE"]) if "RMSE" in reported_row else float("nan"),
            "Curve_based_R2": safe_r2(validation_obs, validation_median),
            "Curve_based_RMSE": rmse(validation_obs, validation_median),
            "PICP_50": pi50_coverage,
            "PICP_80": pi80_coverage,
            "PICP_90": pi90_coverage,
            "PICP_95": pi95_coverage,
            "PI50_mean_width": pi50_width,
            "PI80_mean_width": pi80_width,
            "PI90_mean_width": pi90_width,
            "PI95_mean_width": pi95_width,
            "PI95_median_width": width_summary["median"],
            "PI95_min_width": width_summary["min"],
            "PI95_max_width": width_summary["max"],
            "Increment_RMSE": rmse(increment_obs, increment_median),
            "Increment_Bias": bias(increment_obs, increment_median),
            "Increment_PICP_95": float(np.mean((increment_obs >= increment_lower) & (increment_obs <= increment_upper))),
            "Increment_PI95_mean_width": increment_width_summary["mean"],
            "Increment_PI95_min_width": increment_width_summary["min"],
            "Increment_PI95_max_width": increment_width_summary["max"],
        }
        tree_rows.append(tree_row)

        sensitivity_entry: dict[str, float | str] = {"Sample": sample, "AgeGroup": age_group}
        for label, cap in caps:
            sensitivity_entry[f"Weighted_R2_cap_{label}"] = weighted_r2(
                validation_obs, validation_median, validation_widths, cap
            )
        sensitivity_rows.append(sensitivity_entry)

        overall_payload["trees"].append(
            {
                "Sample": sample,
                "AgeGroup": age_group,
                "Reported_R2": tree_row["Reported_R2"],
                "Reported_RMSE": tree_row["Reported_RMSE"],
                "Curve_based_R2": tree_row["Curve_based_R2"],
                "Curve_based_RMSE": tree_row["Curve_based_RMSE"],
                "Increment_RMSE": tree_row["Increment_RMSE"],
                "Increment_Bias": tree_row["Increment_Bias"],
                "PI95_mean_width": tree_row["PI95_mean_width"],
            }
        )

    metrics_df = pd.DataFrame(tree_rows).sort_values(["AgeOrder", "Sample"]).reset_index(drop=True)
    sensitivity_df = pd.DataFrame(sensitivity_rows).sort_values(["AgeGroup", "Sample"]).reset_index(drop=True)

    overall_df = pd.DataFrame(
        [
            {
                "Metric": "Mean reported cumulative R2",
                "Value": metrics_df["Reported_R2"].mean(),
            },
            {
                "Metric": "Trees with reported R2 > 0.8",
                "Value": float((metrics_df["Reported_R2"] > 0.8).sum()),
            },
            {
                "Metric": "Trees with reported R2 > 0.9",
                "Value": float((metrics_df["Reported_R2"] > 0.9).sum()),
            },
            {
                "Metric": "Mean reported cumulative RMSE (mm)",
                "Value": metrics_df["Reported_RMSE"].mean(),
            },
            {
                "Metric": "Mean curve-based R2 from bundled curves",
                "Value": metrics_df["Curve_based_R2"].mean(),
            },
            {
                "Metric": "Mean curve-based RMSE from bundled curves (mm)",
                "Value": metrics_df["Curve_based_RMSE"].mean(),
            },
            {
                "Metric": "Mean 95% PI coverage",
                "Value": metrics_df["PICP_95"].mean(),
            },
            {
                "Metric": "Mean 95% PI width (mm)",
                "Value": metrics_df["PI95_mean_width"].mean(),
            },
            {
                "Metric": "Min 95% PI width (mm)",
                "Value": float(metrics_df["PI95_min_width"].min()),
            },
            {
                "Metric": "Max 95% PI width (mm)",
                "Value": float(metrics_df["PI95_max_width"].max()),
            },
            {
                "Metric": "Mean increment RMSE (mm)",
                "Value": metrics_df["Increment_RMSE"].mean(),
            },
            {
                "Metric": "Mean increment bias (mm)",
                "Value": metrics_df["Increment_Bias"].mean(),
            },
            {
                "Metric": "Mean increment 95% PI width (mm)",
                "Value": metrics_df["Increment_PI95_mean_width"].mean(),
            },
        ]
    )

    sensitivity_summary_rows = []
    for label, _ in caps:
        col = f"Weighted_R2_cap_{label}"
        sensitivity_summary_rows.append(
            {
                "Cap_mm": label,
                "Mean_weighted_R2": float(sensitivity_df[col].mean()),
                "Median_weighted_R2": float(sensitivity_df[col].median()),
                "Min_weighted_R2": float(sensitivity_df[col].min()),
                "Max_weighted_R2": float(sensitivity_df[col].max()),
            }
        )
    sensitivity_summary_df = pd.DataFrame(sensitivity_summary_rows)

    metrics_df.to_csv(output_dir / "validation_tree_metrics.csv", index=False)
    sensitivity_df.to_csv(output_dir / "weighted_r2_sensitivity_by_tree.csv", index=False)
    sensitivity_summary_df.to_csv(output_dir / "weighted_r2_sensitivity_summary.csv", index=False)
    overall_df.to_csv(output_dir / "validation_overall_summary.csv", index=False)
    (output_dir / "validation_overall_summary.json").write_text(
        json.dumps(overall_payload, indent=2),
        encoding="utf-8",
    )

    make_revision_plot(metrics_df, output_dir)

    (output_dir / "validation_overall_summary.tex").write_text(
        build_latex_table(overall_df, ["Metric", "Value"], {"Value": ".3f"}),
        encoding="utf-8",
    )
    (output_dir / "weighted_r2_sensitivity_summary.tex").write_text(
        build_latex_table(
            sensitivity_summary_df,
            ["Cap_mm", "Mean_weighted_R2", "Median_weighted_R2", "Min_weighted_R2", "Max_weighted_R2"],
            {
                "Mean_weighted_R2": ".3f",
                "Median_weighted_R2": ".3f",
                "Min_weighted_R2": ".3f",
                "Max_weighted_R2": ".3f",
            },
        ),
        encoding="utf-8",
    )

    (output_dir / "revision_validation_notes.md").write_text(
        "\n".join(
            [
                "# Revision Validation Analysis",
                "",
                f"- Source results: `{results_path.as_posix()}`",
                f"- Reported R2/RMSE source: `{metrics_path.as_posix()}`",
                f"- Tree metrics: `{(output_dir / 'validation_tree_metrics.csv').as_posix()}`",
                f"- Weighted R2 sensitivity: `{(output_dir / 'weighted_r2_sensitivity_summary.csv').as_posix()}`",
                f"- Plot: `{(output_dir / 'revision_validation_metrics.png').as_posix()}`",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
