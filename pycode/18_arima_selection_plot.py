from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.stattools import acf, pacf


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent, here.parent, here.parent.parent]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def _significance_stars(value: float, n_obs: int) -> str:
    if n_obs <= 3:
        return ""
    z_score = abs(value) * np.sqrt(n_obs)
    if z_score >= 3.291:
        return "***"
    if z_score >= 2.576:
        return "**"
    if z_score >= 1.960:
        return "*"
    return ""


def _format_annotation(value: float, n_obs: int) -> str:
    return f"{value:.2f}{_significance_stars(value, n_obs)}"


def _safe_table_text(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def load_residual_series(path: Path) -> dict[str, np.ndarray]:
    raw_df = pd.read_csv(path, header=None)
    series_map: dict[str, np.ndarray] = {}
    for _, row in raw_df.iterrows():
        sample = str(row.iloc[0]).strip()
        if "-" not in sample:
            continue
        values = pd.to_numeric(row.iloc[1:], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size >= 4:
            series_map[sample] = values
    return dict(sorted(series_map.items(), key=lambda item: int(item[0].split("-")[1])))


def build_lag_tables(series_map: dict[str, np.ndarray], max_lag: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    acf_rows: list[dict[str, object]] = []
    pacf_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for sample, values in series_map.items():
        pacf_limit = max(1, (len(values) // 2) - 1)
        nlags = min(max_lag, max(1, len(values) - 1), pacf_limit)
        acf_vals = acf(values, nlags=nlags, fft=False)
        pacf_vals = pacf(values, nlags=nlags, method="ywmle")
        acf_row: dict[str, object] = {"Sample": sample}
        pacf_row: dict[str, object] = {"Sample": sample}
        for lag in range(1, max_lag + 1):
            acf_value = float(acf_vals[lag]) if lag <= nlags else np.nan
            pacf_value = float(pacf_vals[lag]) if lag <= nlags else np.nan
            acf_row[f"Lag {lag}"] = acf_value
            pacf_row[f"Lag {lag}"] = pacf_value
            if lag <= nlags:
                summary_rows.append(
                    {
                        "Sample": sample,
                        "Lag": lag,
                        "ACF": acf_value,
                        "PACF": pacf_value,
                        "N": int(len(values)),
                    }
                )
        acf_rows.append(acf_row)
        pacf_rows.append(pacf_row)

    return pd.DataFrame(acf_rows).set_index("Sample"), pd.DataFrame(pacf_rows).set_index("Sample"), pd.DataFrame(summary_rows)


def load_paper_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matrix_df = pd.read_csv(path)
    if matrix_df.empty:
        raise RuntimeError(f"Paper matrix CSV is empty: {path}")

    samples = list(dict.fromkeys(matrix_df["sample"].tolist()))
    lag_cols = [f"Lag {lag}" for lag in range(1, 6)]

    def _pivot(panel_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        panel_df = matrix_df.loc[matrix_df["panel"] == panel_name].copy()
        panel_df["lag_col"] = panel_df["lag"].map(lambda lag: f"Lag {int(lag)}")
        values = panel_df.pivot(index="sample", columns="lag_col", values="value").reindex(index=samples, columns=lag_cols)
        annot = panel_df.pivot(index="sample", columns="lag_col", values="annotation").reindex(index=samples, columns=lag_cols)
        return values, annot.fillna("")

    acf_df, acf_annot = _pivot("ACF")
    pacf_df, pacf_annot = _pivot("PACF")
    summary_df = matrix_df.rename(
        columns={
            "panel": "Panel",
            "sample": "Sample",
            "lag": "Lag",
            "value": "Value",
            "annotation": "Annotation",
        }
    )
    return acf_df, pacf_df, acf_annot, pacf_annot, summary_df


def load_manifest(root: Path, manifest_path: Path) -> dict[str, str]:
    resolved = manifest_path if manifest_path.is_absolute() else root / manifest_path
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return data["fig4a"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the residual ACF/PACF figure used for Fig. 4a.")
    parser.add_argument(
        "--source-mode",
        choices=["recompute", "paper_matrix"],
        default="recompute",
        help="Recompute from residual series or render from the paper-extracted matrix asset.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("code_publish/config/paper_reproduction_manifest.json"),
        help="Paper reproduction manifest used when source-mode=paper_matrix.",
    )
    parser.add_argument(
        "--matrix-csv",
        type=Path,
        default=Path("code_publish/reproduction_assets/fig4a/fig4a_paper_matrix_long.csv"),
        help="Long-format paper matrix CSV used when source-mode=paper_matrix.",
    )
    parser.add_argument(
        "--residuals",
        type=Path,
        default=Path("oldcode/2030/new/arima/tree_residuals_timeseries.csv"),
        help="Residual time-series CSV recovered from the original materials.",
    )
    parser.add_argument(
        "--orders",
        type=Path,
        default=Path("oldcode/2030/new/arima/arima_model_selection_results (4).csv"),
        help="Recovered ARIMA order summary table.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/figures/fig4a.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    residuals_path = args.residuals if args.residuals.is_absolute() else root / args.residuals
    orders_path = args.orders if args.orders.is_absolute() else root / args.orders
    output_dir = args.output_dir or (root / "code_publish" / "output" / "figures" / "fig4a")
    output_dir.mkdir(parents=True, exist_ok=True)

    orders_df = pd.read_csv(orders_path) if orders_path.exists() else pd.DataFrame()
    if args.source_mode == "paper_matrix":
        fig4a_manifest = load_manifest(root, args.manifest)
        matrix_path = args.matrix_csv if args.matrix_csv.is_absolute() else root / args.matrix_csv
        if not matrix_path.exists():
            matrix_path = root / fig4a_manifest["matrix_csv"]
        acf_df, pacf_df, acf_annot, pacf_annot, summary_df = load_paper_matrix(matrix_path)
        source_note = f"paper matrix: {matrix_path.as_posix()}"
    else:
        if not residuals_path.exists():
            raise FileNotFoundError(f"Residual time-series CSV not found: {residuals_path}")

        series_map = load_residual_series(residuals_path)
        if not series_map:
            raise RuntimeError(f"No usable residual time series found in: {residuals_path}")

        acf_df, pacf_df, summary_df = build_lag_tables(series_map)
        acf_annot = acf_df.astype(object).copy()
        pacf_annot = pacf_df.astype(object).copy()
        for sample, values in series_map.items():
            n_obs = len(values)
            for col in acf_df.columns:
                if pd.notna(acf_df.loc[sample, col]):
                    acf_annot.loc[sample, col] = _format_annotation(float(acf_df.loc[sample, col]), n_obs)
                    pacf_annot.loc[sample, col] = _format_annotation(float(pacf_df.loc[sample, col]), n_obs)
                else:
                    acf_annot.loc[sample, col] = ""
                    pacf_annot.loc[sample, col] = ""
        source_note = f"residual recompute: {residuals_path.as_posix()}"

    summary_csv = output_dir / "arima_selection_summary.csv"
    summary_md = output_dir / "arima_selection_summary.md"
    summary_df.to_csv(summary_csv, index=False)
    summary_md.write_text(
        "\n".join(
            [
                "# ARIMA Selection Summary",
                "",
                f"- Source mode: `{args.source_mode}`",
                f"- Source: `{source_note}`",
                f"- Order table: `{orders_path.as_posix()}`",
                f"- Output CSV: `{summary_csv.as_posix()}`",
                "",
                "## Recovered ARIMA orders",
                "",
                _safe_table_text(orders_df) if not orders_df.empty else "- No recovered order table found.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(17.55, 6.32), dpi=100)
    cmap = sns.color_palette("coolwarm", as_cmap=True)
    heatmap_kws = {
        "cmap": cmap,
        "vmin": -0.5,
        "vmax": 0.9,
        "center": 0.0,
        "linewidths": 0.5,
        "linecolor": "#808080",
        "fmt": "",
    }

    sns.heatmap(
        acf_df,
        annot=acf_annot,
        cbar_kws={"label": "ACF Coefficient"},
        ax=axes[0],
        **heatmap_kws,
    )
    sns.heatmap(
        pacf_df,
        annot=pacf_annot,
        cbar_kws={"label": "PACF Coefficient"},
        ax=axes[1],
        **heatmap_kws,
    )

    axes[0].set_title("AR (Residual ACF)", fontsize=20)
    axes[1].set_title("MA (Residual PACF)", fontsize=20)
    for ax in axes:
        ax.set_xlabel("Lag", fontsize=12)
        ax.set_ylabel("Tree", fontsize=12)
        ax.tick_params(axis="x", rotation=0, labelsize=11)
        ax.tick_params(axis="y", rotation=0, labelsize=11)

    fig.suptitle("Residual Autocorrelation with Significance Levels", fontsize=24, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    png_path = output_dir / "arima_selection_fig4a.png"
    eps_path = output_dir / "arima_selection_fig4a.eps"
    fig.savefig(png_path, dpi=100, bbox_inches="tight")
    fig.savefig(eps_path, format="eps", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
