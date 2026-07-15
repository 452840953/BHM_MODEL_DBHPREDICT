from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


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


def von_bertalanffy(t: np.ndarray, eta: float, gamma: float, m: float) -> np.ndarray:
    return (eta / gamma) ** (1 / (1 - m)) * (1 - np.exp(-gamma * (1 - m) * t)) ** (1 / (1 - m))


def fit_one_tree(sub_df: pd.DataFrame) -> dict:
    t = sub_df["Time"].to_numpy(dtype=float)
    y = sub_df["Diameter"].to_numpy(dtype=float)
    sample = str(sub_df["Sample"].iloc[0])
    sample_idx = int(sub_df["Sample_idx"].iloc[0])

    try:
        popt, _ = curve_fit(
            von_bertalanffy,
            t,
            y,
            p0=(0.5, 0.05, 0.5),
            bounds=((1e-8, 1e-8, 1e-8), (np.inf, np.inf, 0.999999)),
            maxfev=10000,
        )
        eta, gamma, m = [float(v) for v in popt]
        pred = von_bertalanffy(t, eta, gamma, m)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1 - np.sum((y - pred) ** 2) / ss_tot) if ss_tot > 0 else float("nan")
        status = "ok"
    except Exception as exc:
        eta = gamma = m = float("nan")
        pred = np.full_like(y, np.nan, dtype=float)
        rmse = float("nan")
        r2 = float("nan")
        status = f"fail: {exc}"

    return {
        "Sample": sample,
        "Sample_idx": sample_idx,
        "eta": eta,
        "gamma": gamma,
        "m": m,
        "R2": r2,
        "RMSE": rmse,
        "status": status,
        "t": t,
        "y": y,
        "pred": pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit von Bertalanffy curves tree by tree.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/tree_vonbertalanffy.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = root / "long_data_for_tree.csv"
    output_dir = args.output_dir or (root / "code_publish" / "output" / "tree_vonbertalanffy")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    df["Sample"] = pd.Categorical(df["Sample"])
    df["Sample_idx"] = df["Sample"].cat.codes

    sample_order = list(df["Sample"].cat.categories)
    results = []
    for sample in sample_order:
        sub_df = df[df["Sample"] == sample].sort_values("Time")
        results.append(fit_one_tree(sub_df))

    result_rows = []
    fit_records = []
    for res in results:
        result_rows.append(
            {
                "Sample": res["Sample"],
                "Sample_idx": res["Sample_idx"],
                "eta": res["eta"],
                "gamma": res["gamma"],
                "m": res["m"],
                "R2": res["R2"],
                "RMSE": res["RMSE"],
                "status": res["status"],
            }
        )
        if np.isfinite(res["R2"]):
            fit_records.append(res)

    result_df = pd.DataFrame(result_rows).sort_values("Sample_idx")
    csv_path = output_dir / "von_bertalanffy_fit_params.csv"
    result_df.to_csv(csv_path, index=False)

    n_cols = 4
    n_rows = math.ceil(len(results) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.8 * n_rows), sharex=False, sharey=False)
    axes = np.array(axes).reshape(-1)

    for ax, res in zip(axes, results):
        ax.scatter(res["t"], res["y"], s=18, alpha=0.75, label="Observed")
        if np.isfinite(res["R2"]):
            grid = np.linspace(float(np.min(res["t"])), float(np.max(res["t"])), 120)
            ax.plot(grid, von_bertalanffy(grid, res["eta"], res["gamma"], res["m"]), color="navy", linewidth=1.6)
        ax.set_title(res["Sample"])
        ax.set_xlabel("Time")
        ax.set_ylabel("Diameter")
        ax.grid(alpha=0.2)

    for ax in axes[len(results):]:
        ax.axis("off")

    fig.suptitle("Tree-level von Bertalanffy Fits", y=1.01)
    fig.tight_layout()
    plot_path = output_dir / "von_bertalanffy_fit_grid.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_path = output_dir / "von_bertalanffy_fit.md"
    success_count = int(result_df["status"].eq("ok").sum())
    fail_count = int(len(result_df) - success_count)
    summary_lines = [
        "# Tree von Bertalanffy Fit",
        "",
        f"- Source: `{data_path.as_posix()}`",
        f"- Output table: `{csv_path.as_posix()}`",
        f"- Output plot: `{plot_path.as_posix()}`",
        f"- Trees: {len(result_df)}",
        f"- Successful fits: {success_count}",
        f"- Failed fits: {fail_count}",
        "",
        "## Top R2",
        "",
    ]
    top = result_df.loc[result_df["R2"].notna()].sort_values("R2", ascending=False).head(10)
    for _, row in top.iterrows():
        summary_lines.append(f"- `{row['Sample']}`: R2={row['R2']:.6f}, RMSE={row['RMSE']:.6f}")
    summary_lines.append("")
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")


if __name__ == "__main__":
    main()

