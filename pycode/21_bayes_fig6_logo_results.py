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

from legacy_utils import classify_tree_age_by_sample, resolve_project_root


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.square(y_true - np.mean(y_true))))
    if denom <= 0:
        return float("nan")
    numer = float(np.sum(np.square(y_true - y_pred)))
    return float(1 - numer / denom)


def calculate_picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    covered = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(covered))


def _parse_series(value: str) -> np.ndarray:
    return np.asarray(ast.literal_eval(value), dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the paper-style Figure 6 LOGO validation plot.")
    parser.add_argument(
        "--extended-results",
        type=Path,
        default=Path("code_publish/output/results/2026-07-10/fig6/all_extended_results.csv"),
        help="Recovered extended validation results CSV.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/fig6_logo/conditional_sampling_results.csv"),
        help="Recovered LOGO summary metrics CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/figures/fig6.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    results_path = args.extended_results if args.extended_results.is_absolute() else root / args.extended_results
    metrics_path = args.metrics if args.metrics.is_absolute() else root / args.metrics
    output_dir = args.output_dir or (root / "code_publish" / "output" / "figures" / "fig6")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_path.exists():
        raise FileNotFoundError(f"Extended-results file not found: {results_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    df_data = pd.read_csv(root / "long_data_for_tree.csv").dropna(subset=["Diameter"]).copy()
    results_df = pd.read_csv(results_path)
    metrics_df = pd.read_csv(metrics_path)
    metrics_map = metrics_df.set_index("Sample").to_dict("index") if not metrics_df.empty and "Sample" in metrics_df.columns else {}

    tree_infos: list[dict[str, object]] = []
    for _, row in results_df.iterrows():
        sample = str(row["Sample"])
        val_df = df_data[df_data["Sample"] == sample].sort_values(by="Time")
        if val_df.empty:
            continue
        t_obs = val_df["Time"].to_numpy(dtype=float)
        y_obs = val_df["Diameter"].to_numpy(dtype=float)
        split_idx = max(1, len(t_obs) // 2)
        t_half = t_obs[:split_idx]
        y_half = y_obs[:split_idx]
        t_rest = t_obs[split_idx:]
        y_rest = y_obs[split_idx:]

        t_ext = _parse_series(row["t_extended"])
        median = _parse_series(row["Median"])
        lower = _parse_series(row["Lower"])
        upper = _parse_series(row["Upper"])

        pred_func = interp1d(t_ext, median, kind="linear", fill_value="extrapolate")
        low_func = interp1d(t_ext, lower, kind="linear", fill_value="extrapolate")
        up_func = interp1d(t_ext, upper, kind="linear", fill_value="extrapolate")
        pred_on_val = pred_func(t_rest)
        low_on_val = low_func(t_rest)
        up_on_val = up_func(t_rest)

        metrics_row = metrics_map.get(sample, {})
        r2_value = float(metrics_row["R2"]) if "R2" in metrics_row else calculate_r2(y_rest, pred_on_val)
        rmse = float(metrics_row["RMSE"]) if "RMSE" in metrics_row else float(np.sqrt(np.mean(np.square(y_rest - pred_on_val))))
        picp = calculate_picp(y_rest, low_on_val, up_on_val)

        tree_infos.append(
            {
                "Sample": sample,
                "AgeGroup": classify_tree_age_by_sample(sample),
                "Time_obs": t_obs,
                "Y_obs": y_obs,
                "Time_half": t_half,
                "Y_half": y_half,
                "Time_rest": t_rest,
                "Y_rest": y_rest,
                "Time_ext": t_ext,
                "Median": median,
                "Lower": lower,
                "Upper": upper,
                "R2": r2_value,
                "RMSE": rmse,
                "PICP": picp,
            }
        )

    age_order = {"Young": 0, "Middle": 1, "Old": 2}
    tree_infos = sorted(tree_infos, key=lambda item: (age_order[str(item["AgeGroup"])], str(item["Sample"])))
    color_cycle = plt.cm.tab20(np.linspace(0.03, 0.97, max(len(tree_infos), 1)))

    fig = plt.figure(figsize=(24, 16))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 2.1], wspace=0.08)
    ax_summary = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(4, 4, wspace=0.28, hspace=0.38)

    summary_rows: list[dict[str, object]] = []
    for idx, info in enumerate(tree_infos):
        color = color_cycle[idx]
        sample = str(info["Sample"])
        age_group = str(info["AgeGroup"])
        t_half = np.asarray(info["Time_half"], dtype=float)
        y_half = np.asarray(info["Y_half"], dtype=float)
        t_rest = np.asarray(info["Time_rest"], dtype=float)
        y_rest = np.asarray(info["Y_rest"], dtype=float)
        t_ext = np.asarray(info["Time_ext"], dtype=float)
        median = np.asarray(info["Median"], dtype=float)
        lower = np.asarray(info["Lower"], dtype=float)
        upper = np.asarray(info["Upper"], dtype=float)

        ax_summary.scatter(t_half, y_half, color=color, s=10, alpha=0.92)
        ax_summary.scatter(t_rest, y_rest, color=color, s=10, alpha=0.45, marker="x")
        ax_summary.plot(t_ext, median, color=color, linewidth=1.15, alpha=0.95)
        ax_summary.fill_between(t_ext, lower, upper, color=color, alpha=0.06)

        panel_ax = fig.add_subplot(right[idx // 4, idx % 4])
        panel_ax.scatter(t_half, y_half, color="dodgerblue", s=14, label="Training (Half)")
        panel_ax.scatter(t_rest, y_rest, color="limegreen", s=14, label="Validation (Rest)")
        panel_ax.plot(t_ext, median, color="navy", linewidth=1.5, label="Predicted Median")
        panel_ax.fill_between(t_ext, lower, upper, color="skyblue", alpha=0.3)
        panel_ax.axvline(t_half[-1], color="gray", linestyle="--", linewidth=0.8, label="Split Point")
        panel_ax.set_title(
            f"Tree: {sample} ({age_group})\n$R^2$={info['R2']:.2f}, RMSE={info['RMSE']:.2f}, PICP={info['PICP']:.2f}",
            fontsize=8,
        )
        panel_ax.set_xlabel("Time (years)", fontsize=8)
        panel_ax.set_ylabel("Diameter (mm)", fontsize=8)
        panel_ax.tick_params(labelsize=7)
        panel_ax.grid(alpha=0.20, linewidth=0.5)
        panel_ax.legend(fontsize=6, loc="lower right")

        summary_rows.append(
            {
                "Sample": sample,
                "AgeGroup": age_group,
                "R2": float(info["R2"]),
                "RMSE": float(info["RMSE"]),
                "PICP": float(info["PICP"]),
            }
        )

    for idx in range(len(tree_infos), 16):
        empty_ax = fig.add_subplot(right[idx // 4, idx % 4])
        empty_ax.axis("off")

    ax_summary.set_title("Tree Growth Prediction and Extrapolation (All Trees)", fontsize=12)
    ax_summary.set_xlabel("Time (years)")
    ax_summary.set_ylabel("Diameter (mm)")
    ax_summary.grid(alpha=0.18, linewidth=0.5)
    ax_summary.spines["top"].set_visible(False)
    ax_summary.spines["right"].set_visible(False)

    metric_text = (
        f"Recovered LOGO metrics rows: {len(metrics_df)}\n"
        f"Mean R2 = {metrics_df['R2'].mean():.3f}\n"
        f"Mean RMSE = {metrics_df['RMSE'].mean():.3f}"
    )
    ax_summary.text(0.02, 0.98, metric_text, transform=ax_summary.transAxes, ha="left", va="top", fontsize=9)

    fig.text(0.03, 0.985, "(a)", fontsize=12, fontweight="bold", ha="left", va="top")
    fig.text(0.40, 0.985, "(b)", fontsize=12, fontweight="bold", ha="left", va="top")
    fig.suptitle("Fig. 6: BHM model testing results based on the LOGO strategy", fontsize=15, y=0.998)

    png_path = output_dir / "figure6_logo_results.png"
    pdf_path = output_dir / "figure6_logo_results.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(output_dir / "figure6_logo_summary.csv", index=False)
    (output_dir / "figure6_logo_summary.md").write_text(
        "\n".join(
            [
                "# Figure 6 Output",
                "",
                f"- Extended results source: `{results_path.as_posix()}`",
                f"- LOGO metrics source: `{metrics_path.as_posix()}`",
                f"- PNG: `{png_path.as_posix()}`",
                f"- PDF: `{pdf_path.as_posix()}`",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

