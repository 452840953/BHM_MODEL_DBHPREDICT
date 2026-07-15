from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from legacy_utils import resolve_project_root

KEYWORDS = [
    "tree_residuals_timeseries",
    "acf",
    "pacf",
    "Residual ACF",
    "Residual PACF",
    "heatmap",
    "tree_ring_lag_correlation",
    "arima_model_selection_results",
]


def extract_notebook_hits(notebook_path: Path) -> list[dict[str, object]]:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    hits: list[dict[str, object]] = []
    for cell_index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not any(keyword.lower() in source.lower() for keyword in KEYWORDS):
            continue
        outputs = cell.get("outputs", [])
        output_types = [str(output.get("output_type", "")) for output in outputs]
        output_has_image = any("image/png" in output.get("data", {}) for output in outputs if isinstance(output, dict))
        hits.append(
            {
                "notebook_path": notebook_path.as_posix(),
                "cell_index": cell_index,
                "source_preview": source[:3000],
                "output_types": ", ".join(output_types),
                "output_has_image": output_has_image,
            }
        )
    return hits


def preview_csv(path: Path, max_rows: int = 8) -> str:
    df = pd.read_csv(path)
    preview = df.head(max_rows).copy()
    header = " | ".join(str(col) for col in preview.columns)
    separator = " | ".join(["---"] * len(preview.columns))
    rows = [
        " | ".join("" if pd.isna(value) else str(value) for value in row)
        for row in preview.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_markdown_report(
    notebook_hits: list[dict[str, object]],
    lag_corr_path: Path,
    residual_path: Path,
    arima_path: Path,
    summary_path: Path,
    image_path: Path,
    output_path: Path,
) -> None:
    lines: list[str] = []
    lines.append("# Fig.4a Heatmap Source Audit")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append("- Available notebook code shows that the Fig.4a-style heatmap was generated from `tree_residuals_timeseries.csv` by computing ACF/PACF in memory, not by loading `tree_ring_lag_correlation (1).csv`.")
    lines.append("- The persisted file `tree_ring_lag_correlation (1).csv` is therefore not the matrix source used by the notebook heatmap cell.")
    lines.append("- The project currently contains the residual time series, ARIMA summary tables, and the exported heatmap image `下载.png`, but it does not contain a saved ACF/PACF matrix CSV that exactly preserves the notebook heatmap input matrix.")
    lines.append("")

    lines.append("## Source Files")
    lines.append("")
    lines.append(f"- Residual series input: `{residual_path.as_posix()}`")
    lines.append(f"- ARIMA model-selection table: `{arima_path.as_posix()}`")
    lines.append(f"- Autocorrelation summary table: `{summary_path.as_posix()}`")
    lines.append(f"- Lag-correlation CSV found in folder: `{lag_corr_path.as_posix()}`")
    lines.append(f"- Exported heatmap image found in folder: `{image_path.as_posix()}`")
    lines.append("")

    lines.append("## Notebook Evidence")
    lines.append("")
    if not notebook_hits:
        lines.append("No ACF/PACF-related notebook cells were found.")
    else:
        for hit in notebook_hits:
            lines.append(
                f"### `{hit['notebook_path']}` cell `{hit['cell_index']}`"
            )
            lines.append("")
            lines.append(f"- Output types: `{hit['output_types']}`")
            lines.append(f"- Has embedded image output: `{hit['output_has_image']}`")
            lines.append("")
            lines.append("```python")
            lines.append(str(hit["source_preview"]).rstrip())
            lines.append("```")
            lines.append("")

    lines.append("## CSV Previews")
    lines.append("")
    lines.append("### `tree_ring_lag_correlation (1).csv`")
    lines.append("")
    lines.append(preview_csv(lag_corr_path))
    lines.append("")
    lines.append("### `arima_model_selection_results (4).csv`")
    lines.append("")
    lines.append(preview_csv(arima_path))
    lines.append("")
    lines.append("### `tree_growth_autocorrelation_summary (2).csv`")
    lines.append("")
    lines.append(preview_csv(summary_path))
    lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append("- The notebook heatmap cell reads `tree_residuals_timeseries.csv`, then derives `acf_df` and `pacf_df` on the fly.")
    lines.append("- In the same oldcode folder, `tree_ring_lag_correlation (1).csv` stores only `Lag1_corr`, `Lag2_corr`, and `Lag3_corr`; it is not referenced by the notebook heatmap cell.")
    lines.append("- Because the notebook does not save `acf_df` / `pacf_df` as CSV before plotting, the exact matrix used for the final heatmap image is not preserved as a standalone file in the repository.")
    lines.append("- That means the closest available provenance chain is: `tree_residuals_timeseries.csv` -> notebook ACF/PACF cell -> exported heatmap image `下载.png`.")
    lines.append("")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the real matrix provenance for Fig.4a heatmap generation.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code_publish/output/audit/fig4a_source"),
        help="Directory for audit outputs.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    notebooks = [
        root / "sidisong.ipynb",
        root / "oldcode" / "2030" / "sidisong.ipynb",
    ]
    notebook_hits: list[dict[str, object]] = []
    for notebook_path in notebooks:
        if notebook_path.exists():
            notebook_hits.extend(extract_notebook_hits(notebook_path))

    hits_df = pd.DataFrame(notebook_hits)
    hits_json = output_dir / "notebook_heatmap_hits.json"
    hits_csv = output_dir / "notebook_heatmap_hits.csv"
    if not hits_df.empty:
        hits_df.to_json(hits_json, orient="records", force_ascii=False, indent=2)
        hits_df.to_csv(hits_csv, index=False)
    else:
        hits_json.write_text("[]\n", encoding="utf-8")
        hits_csv.write_text("notebook_path,cell_index,source_preview,output_types,output_has_image\n", encoding="utf-8")

    base = root / "oldcode" / "2030" / "new" / "arima"
    lag_corr_path = base / "tree_ring_lag_correlation (1).csv"
    residual_path = base / "tree_residuals_timeseries.csv"
    arima_path = base / "arima_model_selection_results (4).csv"
    summary_path = base / "tree_growth_autocorrelation_summary (2).csv"
    image_path = base / "下载.png"
    report_md = output_dir / "fig4a_heatmap_source_audit.md"

    write_markdown_report(
        notebook_hits=notebook_hits,
        lag_corr_path=lag_corr_path,
        residual_path=residual_path,
        arima_path=arima_path,
        summary_path=summary_path,
        image_path=image_path,
        output_path=report_md,
    )

    print(f"Saved notebook hit JSON to: {hits_json.as_posix()}")
    print(f"Saved notebook hit CSV to: {hits_csv.as_posix()}")
    print(f"Saved markdown report to: {report_md.as_posix()}")


if __name__ == "__main__":
    main()
