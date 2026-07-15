from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from legacy_utils import resolve_project_root


PARAM_SPECS = [
    ("gamma", r"$\gamma$"),
    ("eta_mu", r"$\eta_{\mu}$"),
    ("eta_sd", r"$\eta_{\sigma}$"),
    ("sigma_0", r"$\sigma_{init}$"),
    ("alpha", r"$\alpha$"),
    ("rho1", r"$\rho_1$"),
    ("rho2", r"$\rho_2$"),
    ("m", r"$m$"),
]

GROUP_ORDER = ["young", "middle", "old"]
GROUP_COLORS = {
    "young": "#8ecae6",
    "middle": "#1d3557",
    "old": "#111111",
}


@dataclass
class StagePosterior:
    stage_label: str
    stage_order: int
    samples: dict[str, np.ndarray]


def _tree_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"trace_tree_(\d+)", path.stem)
    if match:
        return int(match.group(1)), path.name
    return 10**9, path.name


def _extract_scalar_samples(idata: az.InferenceData, param: str) -> np.ndarray:
    stacked = idata.posterior.stack(sample=("chain", "draw"))
    data_array = stacked[param]
    other_dims = [dim for dim in data_array.dims if dim != "sample"]
    if other_dims:
        data_array = data_array.mean(dim=other_dims)
    values = np.asarray(data_array.values).reshape(-1)
    values = values[np.isfinite(values)]
    return values


def _extract_pooled_m_samples(idata: az.InferenceData) -> np.ndarray:
    stacked = idata.posterior.stack(sample=("chain", "draw"))
    data_array = stacked["m"]
    other_dims = [dim for dim in data_array.dims if dim != "sample"]
    if other_dims:
        data_array = data_array.mean(dim=other_dims)
    values = np.asarray(data_array.values).reshape(-1)
    values = values[np.isfinite(values)]
    return values


def _pooled_summary_from_csv(summary_df: pd.DataFrame, prefix: str) -> tuple[float, float]:
    subset = summary_df[summary_df["index"].str.startswith(prefix)].copy()
    if subset.empty:
        raise KeyError(f"Could not find rows starting with '{prefix}'")
    means = subset["mean"].to_numpy(dtype=float)
    sds = subset["sd"].to_numpy(dtype=float)
    pooled_mean = float(np.mean(means))
    pooled_var = float(np.mean(np.square(sds) + np.square(means)) - pooled_mean**2)
    return pooled_mean, float(np.sqrt(max(pooled_var, 1e-12)))


def _normal_samples(mean: float, sd: float, size: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(20260710)
    return rng.normal(loc=mean, scale=max(sd, 1e-6), size=size)


def _load_stage_from_summary(summary_path: Path, stage_label: str, stage_order: int) -> StagePosterior:
    summary_df = pd.read_csv(summary_path)
    samples: dict[str, np.ndarray] = {}
    for param, _ in PARAM_SPECS:
        if param == "m":
            mean, sd = _pooled_summary_from_csv(summary_df, "m[")
        else:
            row = summary_df.loc[summary_df["index"] == param]
            if row.empty:
                raise KeyError(f"Parameter '{param}' not found in {summary_path}")
            mean = float(row["mean"].iloc[0])
            sd = float(row["sd"].iloc[0])
        samples[param] = _normal_samples(mean, sd)
    return StagePosterior(stage_label=stage_label, stage_order=stage_order, samples=samples)


def _load_stage(trace_path: Path, summary_path: Path | None, stage_label: str, stage_order: int) -> StagePosterior:
    if trace_path.exists():
        idata = az.from_netcdf(trace_path)
        samples = {param: _extract_scalar_samples(idata, param) for param, _ in PARAM_SPECS if param != "m"}
        samples["m"] = _extract_pooled_m_samples(idata)
        return StagePosterior(stage_label=stage_label, stage_order=stage_order, samples=samples)
    if summary_path is None or not summary_path.exists():
        raise FileNotFoundError(f"Missing both trace and summary for stage '{stage_label}'")
    return _load_stage_from_summary(summary_path, stage_label, stage_order)


def load_treewise_stages(tree_dir: Path) -> list[StagePosterior]:
    stages: list[StagePosterior] = []
    trace_paths = sorted(tree_dir.glob("trace_tree_*.nc"), key=_tree_sort_key)
    if trace_paths:
        for trace_path in trace_paths:
            match = re.search(r"trace_tree_(\d+)", trace_path.stem)
            if match is None:
                continue
            order = int(match.group(1))
            summary_path = tree_dir / f"summary_tree_{order}.csv"
            stages.append(_load_stage(trace_path, summary_path, f"Tree {order}", order))
        return stages

    summary_paths = sorted(tree_dir.glob("summary_tree_*.csv"), key=_tree_sort_key)
    for summary_path in summary_paths:
        match = re.search(r"summary_tree_(\d+)", summary_path.stem)
        if match is None:
            continue
        order = int(match.group(1))
        stages.append(_load_stage_from_summary(summary_path, f"Tree {order}", order))
    return stages


def load_groupwise_stages(group_dir: Path) -> list[StagePosterior]:
    stages: list[StagePosterior] = []
    for order, group_name in enumerate(GROUP_ORDER, start=1):
        trace_path = group_dir / f"trace_group_{group_name}.nc"
        summary_path = group_dir / f"summary_group_{group_name}.csv"
        stages.append(_load_stage(trace_path, summary_path, group_name, order))
    return stages


def _density_curve(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if samples.size < 8:
        center = float(np.mean(samples)) if samples.size else 0.0
        spread = float(np.std(samples)) if samples.size else 1.0
        spread = max(spread, 1e-3)
        x_vals = np.linspace(center - 4 * spread, center + 4 * spread, 200)
        y_vals = np.exp(-0.5 * np.square((x_vals - center) / spread))
        return x_vals, y_vals

    low = float(np.quantile(samples, 0.005))
    high = float(np.quantile(samples, 0.995))
    if np.isclose(low, high):
        low -= 1e-3
        high += 1e-3
    hist, edges = np.histogram(samples, bins=60, range=(low, high), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    x_vals = np.linspace(low, high, 256)
    y_vals = np.interp(x_vals, centers, hist, left=0.0, right=0.0)
    return x_vals, y_vals


def _plot_param_cell(
    fig: plt.Figure,
    cell_spec,
    param: str,
    label: str,
    stages: list[StagePosterior],
    colors: list,
    stage_ticks: list[int],
    stage_ticklabels: list[str],
    show_stage_labels: bool,
) -> list[dict[str, object]]:
    subgrid = cell_spec.subgridspec(3, 1, height_ratios=[1.0, 0.9, 1.55], hspace=0.06)
    ax_mean = fig.add_subplot(subgrid[0, 0])
    ax_sd = fig.add_subplot(subgrid[1, 0], sharex=ax_mean)
    ax_density = fig.add_subplot(subgrid[2, 0])

    means = [float(np.mean(stage.samples[param])) for stage in stages]
    sds = [float(np.std(stage.samples[param], ddof=1)) for stage in stages]

    ax_mean.plot(stage_ticks, means, color="black", linewidth=1.4, zorder=2)
    ax_mean.scatter(stage_ticks, means, c=colors, s=16, zorder=3)
    ax_mean.set_title(label, fontsize=10, pad=2)
    ax_mean.tick_params(axis="x", labelbottom=False, length=2)
    ax_mean.tick_params(axis="y", labelsize=7, length=2)
    ax_mean.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax_mean.spines["top"].set_visible(False)
    ax_mean.spines["right"].set_visible(False)

    ax_sd.plot(stage_ticks, sds, color="#666666", linestyle="--", linewidth=1.2, zorder=2)
    ax_sd.scatter(stage_ticks, sds, c=colors, s=16, zorder=3)
    if show_stage_labels:
        ax_sd.set_xticks(stage_ticks)
        ax_sd.set_xticklabels(stage_ticklabels, fontsize=7)
        ax_sd.set_xlabel("Stage", fontsize=8)
    else:
        ax_sd.tick_params(axis="x", labelbottom=False, length=2)
    ax_sd.tick_params(axis="y", labelsize=7, length=2)
    ax_sd.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax_sd.spines["top"].set_visible(False)
    ax_sd.spines["right"].set_visible(False)

    summary_rows: list[dict[str, object]] = []
    for idx, stage in enumerate(stages):
        x_vals, y_vals = _density_curve(stage.samples[param])
        ax_density.plot(x_vals, y_vals, color=colors[idx], linewidth=1.6, alpha=0.95)
        summary_rows.append(
            {
                "stage_label": stage.stage_label,
                "stage_order": stage.stage_order,
                "parameter": param,
                "mean": means[idx],
                "sd": sds[idx],
            }
        )

    ax_density.tick_params(axis="y", left=False, labelleft=False)
    ax_density.tick_params(axis="x", labelsize=7, length=2)
    ax_density.spines["top"].set_visible(False)
    ax_density.spines["right"].set_visible(False)
    ax_density.spines["left"].set_visible(False)
    ax_density.grid(axis="x", alpha=0.08, linewidth=0.5)
    ax_density.set_xticks(ax_density.get_xticks())

    return summary_rows


def build_figure(
    tree_stages: list[StagePosterior],
    group_stages: list[StagePosterior],
    output_dir: Path,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(22, 12.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.10)
    left = outer[0, 0].subgridspec(2, 4, wspace=0.30, hspace=0.24)
    right = outer[0, 1].subgridspec(2, 4, wspace=0.30, hspace=0.24)

    tree_colors = plt.cm.viridis(np.linspace(0.08, 0.95, len(tree_stages)))
    group_colors = [GROUP_COLORS[stage.stage_label] for stage in group_stages]

    all_rows: list[dict[str, object]] = []
    for idx, (param, label) in enumerate(PARAM_SPECS):
        row, col = divmod(idx, 4)
        all_rows.extend(
            _plot_param_cell(
                fig=fig,
                cell_spec=left[row, col],
                param=param,
                label=label,
                stages=tree_stages,
                colors=list(tree_colors),
                stage_ticks=[stage.stage_order for stage in tree_stages],
                stage_ticklabels=[str(stage.stage_order) for stage in tree_stages],
                show_stage_labels=row == 1,
            )
        )
        for row_item in all_rows[-len(tree_stages) :]:
            row_item["panel"] = "treewise"

    for idx, (param, label) in enumerate(PARAM_SPECS):
        row, col = divmod(idx, 4)
        all_rows.extend(
            _plot_param_cell(
                fig=fig,
                cell_spec=right[row, col],
                param=param,
                label=label,
                stages=group_stages,
                colors=group_colors,
                stage_ticks=[stage.stage_order for stage in group_stages],
                stage_ticklabels=[stage.stage_label for stage in group_stages],
                show_stage_labels=row == 1,
            )
        )
        for row_item in all_rows[-len(group_stages) :]:
            row_item["panel"] = "groupwise"

    fig.text(
        0.03,
        0.985,
        "(a) Tree-wise dynamic updating process",
        fontsize=13,
        ha="left",
        va="top",
    )
    fig.text(
        0.53,
        0.985,
        "(b) Age-wise dynamic updating process",
        fontsize=13,
        ha="left",
        va="top",
    )

    tree_mapper = plt.cm.ScalarMappable(
        cmap=plt.cm.viridis,
        norm=plt.Normalize(vmin=1, vmax=len(tree_stages)),
    )
    colorbar = fig.colorbar(
        tree_mapper,
        ax=fig.axes[:24],
        fraction=0.012,
        pad=0.01,
        location="bottom",
        shrink=0.85,
    )
    colorbar.set_label("Tree-wise updating stage", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)

    legend_handles = [
        plt.Line2D([0], [0], color=GROUP_COLORS[name], linewidth=2.0, label=name)
        for name in GROUP_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        title="Age-wise updating stage",
        loc="lower right",
        bbox_to_anchor=(0.985, 0.03),
        fontsize=8,
        title_fontsize=9,
        frameon=False,
    )

    fig.suptitle("Fig. 7: Illustration of posterior distribution shifts during model updating", fontsize=16, y=1.01)
    png_path = output_dir / "figure7_parameter_updates.png"
    pdf_path = output_dir / "figure7_parameter_updates.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary_df = pd.DataFrame(all_rows).sort_values(["panel", "parameter", "stage_order"]).reset_index(drop=True)
    summary_df.to_csv(output_dir / "figure7_parameter_updates_summary.csv", index=False)
    (output_dir / "figure7_parameter_updates.md").write_text(
        "\n".join(
            [
                "# Figure 7 Output",
                "",
                f"- PNG: `{png_path.as_posix()}`",
                f"- PDF: `{pdf_path.as_posix()}`",
                "- Panels: tree-wise and age-wise updating",
                "- Parameters: gamma, eta_mu, eta_sd, sigma_0, alpha, rho1, rho2, pooled m",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the paper-style Figure 7 posterior-updating plot.")
    parser.add_argument(
        "--tree-dir",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/fig7"),
        help="Tree-wise incremental trace directory.",
    )
    parser.add_argument(
        "--group-dir",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/fig7/groupwise"),
        help="Age-wise incremental trace directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/figures/fig7.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    tree_dir = args.tree_dir if args.tree_dir.is_absolute() else root / args.tree_dir
    group_dir = args.group_dir if args.group_dir.is_absolute() else root / args.group_dir
    output_dir = args.output_dir or (root / "code_publish" / "output" / "figures" / "fig7")

    if not tree_dir.exists():
        raise FileNotFoundError(f"Tree-wise weight directory not found: {tree_dir}")
    if not group_dir.exists():
        raise FileNotFoundError(f"Group-wise weight directory not found: {group_dir}")

    tree_stages = load_treewise_stages(tree_dir)
    group_stages = load_groupwise_stages(group_dir)
    if not tree_stages:
        raise RuntimeError(f"No tree-wise stages found under: {tree_dir}")
    if not group_stages:
        raise RuntimeError(f"No group-wise stages found under: {group_dir}")

    build_figure(tree_stages, group_stages, output_dir)


if __name__ == "__main__":
    main()

