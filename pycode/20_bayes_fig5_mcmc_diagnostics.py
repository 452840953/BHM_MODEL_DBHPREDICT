from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from legacy_utils import resolve_project_root


TOP_LAYOUT = [
    ("rho1", r"$\rho_1$"),
    ("eta_sd", r"$\eta_{\sigma}$"),
    ("rho2", r"$\rho_2$"),
    ("sigma_0", r"$\sigma_{init}$"),
    ("gamma", r"$\gamma$"),
    ("alpha", r"$\alpha$"),
    ("eta_mu", r"$\eta_{\mu}$"),
    ("m", r"$m$"),
]


def _stack_samples(idata: az.InferenceData, var_name: str) -> np.ndarray:
    stacked = idata.posterior[var_name].stack(sample=("chain", "draw"))
    values = np.asarray(stacked.values)
    return np.asarray(values)


def _pooled_samples(idata: az.InferenceData, var_name: str) -> np.ndarray:
    values = _stack_samples(idata, var_name)
    if values.ndim > 1:
        values = np.mean(values, axis=0)
    values = np.asarray(values, dtype=float).reshape(-1)
    return values[np.isfinite(values)]


def _density_curve(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    low = float(np.quantile(samples, 0.005))
    high = float(np.quantile(samples, 0.995))
    if np.isclose(low, high):
        low -= 1e-3
        high += 1e-3
    hist, edges = np.histogram(samples, bins=80, range=(low, high), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    x_vals = np.linspace(low, high, 300)
    y_vals = np.interp(x_vals, centers, hist, left=0.0, right=0.0)
    return x_vals, y_vals


def _load_paper_manifest(root: Path, manifest_path: Path) -> tuple[Path, Path]:
    resolved_manifest = manifest_path if manifest_path.is_absolute() else root / manifest_path
    data = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    fig5 = data["fig5"]
    trace_path = root / fig5["trace"]
    summary_path = root / fig5["summary"]
    return trace_path, summary_path


def _plot_trace(ax: plt.Axes, samples: np.ndarray, label: str) -> None:
    ax.plot(np.arange(samples.size), samples, color="#6cb6ff", linewidth=0.25, alpha=0.9)
    ax.set_title(f"Trace: {label}", fontsize=8, pad=2)
    ax.set_xlabel("Draw", fontsize=6)
    ax.set_ylabel("Value", fontsize=6)
    ax.tick_params(labelsize=6, length=2)


def _plot_posterior(ax: plt.Axes, samples: np.ndarray, label: str) -> tuple[float, float, float]:
    x_vals, y_vals = _density_curve(samples)
    mean_value = float(np.mean(samples))
    hdi_low, hdi_high = np.quantile(samples, [0.025, 0.975])
    ax.plot(x_vals, y_vals, color="#ff7f0e", linewidth=1.2, label="Posterior")
    ax.axvline(mean_value, color="red", linestyle="--", linewidth=0.9, label="Mean")
    ax.set_title(f"Posterior: {label}", fontsize=8, pad=2)
    ax.set_xlabel("Value", fontsize=6)
    ax.set_ylabel("Density", fontsize=6)
    ax.tick_params(labelsize=6, length=2)
    ax.legend(fontsize=5, loc="lower right", frameon=False)
    ax.text(
        0.98,
        0.90,
        f"Mean={mean_value:.3f}\n95% HDI=[{hdi_low:.3f}, {hdi_high:.3f}]",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
    )
    return mean_value, float(hdi_low), float(hdi_high)


def _plot_overlay_density(ax: plt.Axes, samples_2d: np.ndarray, title: str) -> None:
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, samples_2d.shape[0]))
    linestyles = ["-", "--", "-.", ":"]
    for idx in range(samples_2d.shape[0]):
        x_vals, y_vals = _density_curve(samples_2d[idx])
        ax.plot(x_vals, y_vals, color=colors[idx], linewidth=0.9, linestyle=linestyles[idx % len(linestyles)], alpha=0.9)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7, length=2)


def _plot_overlay_trace(ax: plt.Axes, samples_2d: np.ndarray, title: str) -> None:
    colors = plt.cm.tab20(np.linspace(0.0, 1.0, samples_2d.shape[0]))
    thin_idx = np.linspace(0, samples_2d.shape[1] - 1, min(1000, samples_2d.shape[1]), dtype=int)
    for idx in range(samples_2d.shape[0]):
        ax.plot(thin_idx, samples_2d[idx, thin_idx], color=colors[idx], linewidth=0.35, alpha=0.55)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7, length=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the paper-style Figure 5 MCMC diagnostics figure.")
    parser.add_argument(
        "--source-mode",
        choices=["paper_manifest", "explicit"],
        default="paper_manifest",
        help="Use fixed Route 1 paper assets or explicit trace/summary paths.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("code_publish/config/paper_reproduction_manifest.json"),
        help="Paper reproduction manifest used when source-mode=paper_manifest.",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/bayes_models/full/trace_full_model.nc"),
        help="Requested full-model trace file.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("code_publish/output/weights/2026-07-10/bayes_models/full/summary_full_model.csv"),
        help="Requested posterior summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to code_publish/output/figures/fig5.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    if args.source_mode == "paper_manifest":
        trace_path, summary_path = _load_paper_manifest(root, args.manifest)
    else:
        trace_path = args.trace if args.trace.is_absolute() else root / args.trace
        summary_path = args.summary if args.summary.is_absolute() else root / args.summary
    output_dir = args.output_dir or (root / "code_publish" / "output" / "figures" / "fig5")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    plt.style.use("ggplot")
    idata = az.from_netcdf(trace_path)

    fig = plt.figure(figsize=(13.2, 14.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.05], hspace=0.28)
    top = outer[0].subgridspec(4, 4, wspace=0.28, hspace=0.45)
    bottom = outer[1].subgridspec(2, 2, wspace=0.10, hspace=0.38)

    summary_rows: list[dict[str, object]] = []
    for pair_idx, (param, label) in enumerate(TOP_LAYOUT):
        samples = _pooled_samples(idata, param)
        row = pair_idx // 2
        col = (pair_idx % 2) * 2
        ax_trace = fig.add_subplot(top[row, col])
        ax_post = fig.add_subplot(top[row, col + 1])
        _plot_trace(ax_trace, samples, label)
        mean_value, hdi_low, hdi_high = _plot_posterior(ax_post, samples, label)
        summary_rows.append(
            {
                "parameter": param,
                "mean": mean_value,
                "q2.5": hdi_low,
                "q97.5": hdi_high,
                "trace_path": trace_path.as_posix(),
            }
        )

    eta_samples = _stack_samples(idata, "eta")
    m_samples = _stack_samples(idata, "m")
    if eta_samples.ndim != 2 or m_samples.ndim != 2:
        raise RuntimeError("Expected eta and m to be two-dimensional posterior arrays")

    ax_eta_density = fig.add_subplot(bottom[0, 0])
    ax_eta_trace = fig.add_subplot(bottom[0, 1])
    ax_m_density = fig.add_subplot(bottom[1, 0])
    ax_m_trace = fig.add_subplot(bottom[1, 1])

    _plot_overlay_density(ax_eta_density, eta_samples, "eta")
    _plot_overlay_trace(ax_eta_trace, eta_samples, "eta")
    _plot_overlay_density(ax_m_density, m_samples, "m")
    _plot_overlay_trace(ax_m_trace, m_samples, "m")

    fig.text(0.50, 0.985, "Fig. 5: MCMC diagnostics for model parameters", fontsize=18, ha="center", va="top")
    fig.text(0.02, 0.97, "(a) Trace plots and posterior density plots for key parameters", fontsize=12, ha="left", va="top")
    fig.text(
        0.02,
        0.345,
        "(b) Trace plots and posterior distributions for individual-level parameters, providing evidence of sampling convergence and distribution characteristics.",
        fontsize=11,
        ha="left",
        va="top",
    )

    png_path = output_dir / "figure5_mcmc_diagnostics.png"
    pdf_path = output_dir / "figure5_mcmc_diagnostics.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(output_dir / "figure5_key_parameter_summary.csv", index=False)


if __name__ == "__main__":
    main()
