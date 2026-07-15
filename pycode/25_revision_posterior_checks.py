from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

from legacy_utils import resolve_project_root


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
            r"\begin{tabular}{lr}",
            r"\hline",
            header,
            r"\hline",
            body,
            r"\hline",
            r"\end{tabular}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Revision-support posterior checks for the paper Table 3 posterior."
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("code_publish/reproduction_assets/fig5/table3_closest_posterior/trace_full_model.nc"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("code_publish/reproduction_assets/fig5/table3_closest_posterior/summary_full_model.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code_publish/output/revision/posterior"),
    )
    args = parser.parse_args()

    root = resolve_project_root()
    trace_path = args.trace if args.trace.is_absolute() else root / args.trace
    summary_path = args.summary if args.summary.is_absolute() else root / args.summary
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    trace = az.from_netcdf(trace_path)
    summary_df = pd.read_csv(summary_path)
    posterior = trace.posterior.stack(sample=("chain", "draw"))

    rho1 = posterior["rho1"].values.astype(float).ravel()
    rho2 = posterior["rho2"].values.astype(float).ravel()
    stationary_mask = (-1.0 < rho2) & (rho2 < 1.0) & ((rho1 + rho2) < 1.0) & ((rho2 - rho1) < 1.0)

    rho_summary = summary_df.loc[summary_df["index"].isin(["rho1", "rho2"]), ["index", "mean", "sd", "hdi_3%", "hdi_97%"]].copy()
    rho_summary = rho_summary.rename(columns={"index": "Parameter", "mean": "Mean", "sd": "SD", "hdi_3%": "HDI_3", "hdi_97%": "HDI_97"})
    rho_summary.to_csv(output_dir / "rho_posterior_summary.csv", index=False)

    stationarity_df = pd.DataFrame(
        [
            {"Check": "Posterior draws", "Value": float(rho1.size)},
            {"Check": "Stationary draws", "Value": float(np.sum(stationary_mask))},
            {"Check": "Stationary share", "Value": float(np.mean(stationary_mask))},
            {"Check": "rho1 prior center", "Value": 0.270},
            {"Check": "rho1 posterior mean", "Value": float(np.mean(rho1))},
            {"Check": "rho2 prior center", "Value": -0.126},
            {"Check": "rho2 posterior mean", "Value": float(np.mean(rho2))},
        ]
    )
    stationarity_df.to_csv(output_dir / "ar2_stationarity_checks.csv", index=False)

    (output_dir / "ar2_stationarity_checks.tex").write_text(
        build_latex_table(stationarity_df, ["Check", "Value"], {"Value": ".3f"}),
        encoding="utf-8",
    )

    payload = {
        "trace": trace_path.as_posix(),
        "summary": summary_path.as_posix(),
        "rho1_posterior_mean": float(np.mean(rho1)),
        "rho2_posterior_mean": float(np.mean(rho2)),
        "stationary_share": float(np.mean(stationary_mask)),
        "stationary_draws": int(np.sum(stationary_mask)),
        "posterior_draws": int(rho1.size),
        "conditions": {
            "rho2_between_minus1_and_1": True,
            "rho1_plus_rho2_less_than_1": True,
            "rho2_minus_rho1_less_than_1": True,
        },
    }
    (output_dir / "ar2_stationarity_checks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    (output_dir / "revision_posterior_notes.md").write_text(
        "\n".join(
            [
                "# Revision Posterior Checks",
                "",
                f"- Trace source: `{trace_path.as_posix()}`",
                f"- Summary source: `{summary_path.as_posix()}`",
                f"- Stationarity share: `{payload['stationary_share']:.4f}`",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
