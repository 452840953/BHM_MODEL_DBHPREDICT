from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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
        if (candidate / "code_publish" / "output" / "grow_result.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def resolve_clean_grow_result_path(root: Path) -> Path:
    clean_path = root / "code_publish" / "output" / "grow_result.csv"
    if clean_path.exists():
        return clean_path
    legacy_path = root / "grow_result.csv"
    if legacy_path.exists():
        return legacy_path
    raise FileNotFoundError("Could not locate grow_result.csv in code_publish/output or repo root")


def build_heatmap(grow_result: pd.DataFrame) -> pd.DataFrame:
    pivot = grow_result.pivot(index="Model", columns="Sample", values="R2")
    model_order = ["Gompertz", "Logistic", "Mitscherlich", "Richards", "Weibull", "vonBertalanffy"]
    legacy_sample_order = [
        "EB2-1", "EB2-10", "EB2-12", "EB2-13", "EB2-14", "EB2-15", "EB2-16", "EB2-17",
        "EB2-2", "EB2-3", "EB2-4", "EB2-5", "EB2-6", "EB2-7", "EB2-8", "EB2-9",
    ]
    sample_order = [sample for sample in legacy_sample_order if sample in pivot.columns]
    pivot = pivot.reindex(index=model_order)
    return pivot[sample_order]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a heatmap from grow_result.csv.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to code_publish/output/grow_result_heatmap.png.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional markdown summary path. Defaults to code_publish/output/grow_result_heatmap.md.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    data_path = resolve_clean_grow_result_path(root)
    output_path = args.output or (root / "code_publish" / "output" / "grow_result_heatmap.png")
    summary_path = args.summary or (root / "code_publish" / "output" / "grow_result_heatmap.md")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    heatmap_df = build_heatmap(df)

    sns.set_theme(style="white")
    plt.figure(figsize=(22, 5.2))
    sns.heatmap(
        heatmap_df,
        cmap="YlGnBu",
        vmin=0.90,
        vmax=1.00,
        annot=False,
        linewidths=0.35,
        linecolor="#808080",
        cbar_kws={"label": r"$R^2$ Value"},
    )
    plt.title(r"Heatmap of $R^2$ values by Model and Tree", fontsize=22, pad=10)
    plt.xlabel("Sample")
    plt.ylabel("Model")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()

    mean_r2 = heatmap_df.mean(axis=1).sort_values(ascending=False)
    summary_path.write_text(
        "\n".join(
            [
                "# Grow Result Heatmap Summary",
                "",
                f"- Source: `{data_path.as_posix()}`",
                f"- Output image: `{output_path.as_posix()}`",
                f"- Models: {len(heatmap_df)}",
                f"- Samples: {len(heatmap_df.columns)}",
                "",
                "## Mean R2 by Model",
                "",
                *[f"- `{idx}`: {val:.6f}" for idx, val in mean_r2.items()],
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

