from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from legacy_utils import resolve_project_root


def add_trend(ax, x: np.ndarray, y: np.ndarray) -> float:
    coeffs = np.polyfit(x, y, 1)
    x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    y_line = coeffs[0] * x_line + coeffs[1]
    ax.plot(x_line, y_line, color='black', linewidth=1.5, zorder=2)
    return float(pearsonr(x, y)[0])


def main() -> None:
    root = resolve_project_root()
    validation_path = root / 'code_publish' / 'output' / 'revision' / 'validation' / 'validation_tree_metrics.csv'
    observed_path = root / 'code_publish' / 'data' / 'long_data_for_tree.csv'
    output_dir = root / 'code_publish' / 'output' / 'revision' / 'validation'
    output_dir.mkdir(parents=True, exist_ok=True)
    latex_dir = root / 'latex_paper'

    validation_df = pd.read_csv(validation_path)
    observed_df = pd.read_csv(observed_path).dropna(subset=['Diameter']).copy()
    observed_df['Increment'] = observed_df.groupby('Sample')['Diameter'].diff()

    derived_rows: list[dict[str, float | str]] = []
    for sample, group in observed_df.groupby('Sample'):
        group = group.sort_values('Time').reset_index(drop=True)
        observed_n = int(len(group))
        split_idx = max(1, observed_n // 2)
        derived_rows.append(
            {
                'Sample': sample,
                'Observed_n': observed_n,
                'Conditioning_n_true': int(split_idx),
                'Validation_n_true': int(observed_n - split_idx),
                'Increment_SD_full': float(group['Increment'].dropna().std(ddof=1)),
                'Start_validation_diameter': float(group['Diameter'].iloc[split_idx - 1]),
                'End_diameter': float(group['Diameter'].iloc[-1]),
            }
        )

    derived_df = pd.DataFrame(derived_rows)
    summary_df = (
        validation_df.merge(derived_df, on='Sample', how='left')
        .sort_values(['AgeOrder', 'Sample'])
        .reset_index(drop=True)
    )
    summary_df.to_csv(output_dir / 'uncertainty_signal_summary.csv', index=False)

    colors = {'Young': '#1f77b4', 'Middle': '#ff7f0e', 'Old': '#2ca02c'}
    labels = {'Young': 'Young', 'Middle': 'Middle', 'Old': 'Old'}

    plt.rcParams.update(
        {
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.linewidth': 0.8,
            'xtick.direction': 'out',
            'ytick.direction': 'out',
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)

    ax = axes[0]
    for age_group, group in summary_df.groupby('AgeGroup'):
        ax.scatter(
            group['Increment_SD_full'],
            group['PI95_mean_width'],
            s=55,
            color=colors[age_group],
            label=labels[age_group],
            alpha=0.9,
            edgecolor='white',
            linewidth=0.6,
            zorder=3,
        )
    r_left = add_trend(ax, summary_df['Increment_SD_full'].to_numpy(float), summary_df['PI95_mean_width'].to_numpy(float))
    ax.set_xlabel('SD of observed annual DBH increment (mm)')
    ax.set_ylabel('Mean cumulative 95% PI width (mm)')
    ax.set_title('(a) Cumulative-width signal vs growth variability')
    ax.text(0.03, 0.95, f'Pearson r = {r_left:.2f}', transform=ax.transAxes, ha='left', va='top')

    ax = axes[1]
    for age_group, group in summary_df.groupby('AgeGroup'):
        ax.scatter(
            group['Conditioning_n_true'],
            group['Increment_PI95_mean_width'],
            s=55,
            color=colors[age_group],
            label=labels[age_group],
            alpha=0.9,
            edgecolor='white',
            linewidth=0.6,
            zorder=3,
        )
    r_right = add_trend(ax, summary_df['Conditioning_n_true'].to_numpy(float), summary_df['Increment_PI95_mean_width'].to_numpy(float))
    ax.set_xlabel('Conditioning observations before forecasting (n)')
    ax.set_ylabel('Mean increment-level 95% PI width (mm)')
    ax.set_title('(b) Increment-width signal vs conditioning history')
    ax.text(0.03, 0.95, f'Pearson r = {r_right:.2f}', transform=ax.transAxes, ha='left', va='top')
    ax.legend(frameon=False, loc='lower left')

    png_path = latex_dir / 'Figure9_uncertainty_signal.png'
    pdf_path = latex_dir / 'Figure9_uncertainty_signal.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)

    age_group_summary = summary_df.groupby('AgeGroup')[
        [
            'Conditioning_n_true',
            'Validation_n_true',
            'PI95_mean_width',
            'Increment_PI95_mean_width',
            'Increment_SD_full',
            'Start_validation_diameter',
        ]
    ].mean().round(3)
    print(age_group_summary.to_string())
    print(f'corr_cumulative_variability={r_left:.3f}')
    print(f'corr_increment_conditioning={r_right:.3f}')


if __name__ == '__main__':
    main()
