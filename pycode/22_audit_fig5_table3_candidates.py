from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from legacy_utils import resolve_project_root

PAPER_TABLE3_TARGETS = {
    "gamma": 0.2762,
    "eta_mu": 10.2374,
    "eta_sd": 1.2445,
    "sigma_0": 4.8109,
    "alpha": -0.2216,
    "rho1": 1.3506,
    "rho2": -0.4599,
    "m": 0.2862,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_candidate_values(summary_df: pd.DataFrame) -> dict[str, float | None]:
    index_map = {
        str(row["index"]): float(row["mean"])
        for _, row in summary_df.iterrows()
        if pd.notna(row.get("mean"))
    }

    m_values = [value for key, value in index_map.items() if key.startswith("m[")]
    values = {
        "gamma": index_map.get("gamma"),
        "eta_mu": index_map.get("eta_mu"),
        "eta_sd": index_map.get("eta_sd"),
        "sigma_0": index_map.get("sigma_0", index_map.get("sigma")),
        "alpha": index_map.get("alpha"),
        "rho1": index_map.get("rho1"),
        "rho2": index_map.get("rho2"),
        "m": (sum(m_values) / len(m_values)) if m_values else index_map.get("m"),
    }
    return values


def build_record(summary_path: Path) -> dict[str, object]:
    summary_df = pd.read_csv(summary_path)
    values = extract_candidate_values(summary_df)

    trace_path = summary_path.with_name("trace_full_model.nc")
    trace_exists = trace_path.exists()

    record: dict[str, object] = {
        "summary_path": summary_path.as_posix(),
        "trace_path": trace_path.as_posix() if trace_exists else "",
        "summary_parent": summary_path.parent.as_posix(),
        "summary_size_bytes": summary_path.stat().st_size,
        "summary_sha256": file_sha256(summary_path),
        "trace_exists": trace_exists,
        "trace_size_bytes": trace_path.stat().st_size if trace_exists else None,
        "trace_sha256": file_sha256(trace_path) if trace_exists else "",
        "row_count": int(len(summary_df)),
    }

    complete = True
    rel_errors: list[float] = []
    abs_errors: list[float] = []
    for key, target in PAPER_TABLE3_TARGETS.items():
        value = values.get(key)
        record[key] = value
        if value is None:
            complete = False
            record[f"{key}_abs_error"] = None
            record[f"{key}_rel_abs_error"] = None
            continue
        abs_error = abs(value - target)
        rel_abs_error = abs_error / (abs(target) + 1e-12)
        record[f"{key}_abs_error"] = abs_error
        record[f"{key}_rel_abs_error"] = rel_abs_error
        rel_errors.append(rel_abs_error)
        abs_errors.append(abs_error)

    record["complete_for_table3"] = complete
    record["matched_param_count"] = len(rel_errors)
    record["sum_rel_abs_error"] = sum(rel_errors) if rel_errors else None
    record["mean_rel_abs_error"] = (sum(rel_errors) / len(rel_errors)) if rel_errors else None
    record["max_rel_abs_error"] = max(rel_errors) if rel_errors else None
    record["sum_abs_error"] = sum(abs_errors) if abs_errors else None
    return record


def write_markdown_report(all_df: pd.DataFrame, unique_df: pd.DataFrame, output_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Fig.5 / Table 3 Candidate Audit")
    lines.append("")
    lines.append("## Paper Target Values")
    lines.append("")
    for key, value in PAPER_TABLE3_TARGETS.items():
        lines.append(f"- `{key}` = `{value}`")
    lines.append("")

    lines.append("## Best Unique Match")
    lines.append("")
    if unique_df.empty:
        lines.append("No usable `summary_full_model.csv` candidates were found.")
    else:
        best = unique_df.iloc[0]
        lines.append(f"- Summary: `{best['summary_path']}`")
        lines.append(f"- Trace: `{best['trace_path']}`")
        lines.append(f"- Mean relative absolute error: `{best['mean_rel_abs_error']:.6f}`")
        lines.append(f"- Sum relative absolute error: `{best['sum_rel_abs_error']:.6f}`")
        lines.append(f"- Duplicate copies in project: `{int(best['duplicate_count'])}`")
        lines.append("")
        lines.append("### Parameter-by-Parameter Differences")
        lines.append("")
        for key in PAPER_TABLE3_TARGETS:
            value = best[key]
            if pd.isna(value):
                lines.append(f"- `{key}`: missing")
                continue
            lines.append(
                f"- `{key}`: candidate=`{value:.6f}`, paper=`{PAPER_TABLE3_TARGETS[key]:.6f}`, "
                f"abs_error=`{best[f'{key}_abs_error']:.6f}`, rel_abs_error=`{best[f'{key}_rel_abs_error']:.6f}`"
            )
        lines.append("")

    lines.append("## Top Unique Candidates")
    lines.append("")
    if unique_df.empty:
        lines.append("None")
    else:
        top_n = min(10, len(unique_df))
        for rank in range(top_n):
            row = unique_df.iloc[rank]
            lines.append(
                f"{rank + 1}. `{row['summary_path']}` | mean_rel_abs_error=`{row['mean_rel_abs_error']:.6f}` "
                f"| duplicate_count=`{int(row['duplicate_count'])}`"
            )
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Ranking is based on the eight Table 3 parameters: `gamma`, `eta_mu`, `eta_sd`, `sigma_0`, `alpha`, `rho1`, `rho2`, `m`.")
    lines.append("- If a summary does not expose all eight parameters, it is marked incomplete and ranked behind complete candidates.")
    lines.append("- `m` is pooled as the mean of all `m[i]` rows when the summary stores tree-specific `m` values.")
    lines.append("- `trace_full_model.nc` files are scanned alongside each summary and reported with path, size, and SHA-256 hash.")
    lines.append("")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all posterior summary/trace candidates against paper Table 3 values.")
    parser.add_argument(
        "--search-root",
        type=Path,
        default=Path("."),
        help="Root directory to recursively scan for summary_full_model.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code_publish/output/audit/fig5_table3"),
        help="Directory for ranking outputs.",
    )
    args = parser.parse_args()

    root = resolve_project_root()
    search_root = args.search_root if args.search_root.is_absolute() else root / args.search_root
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = sorted(search_root.rglob("summary_full_model.csv"))
    records = [build_record(path) for path in summaries]
    all_df = pd.DataFrame(records)

    if not all_df.empty:
        all_df["duplicate_count"] = all_df.groupby(["summary_sha256", "trace_sha256"])["summary_path"].transform("count")
        all_df = all_df.sort_values(
            by=["complete_for_table3", "mean_rel_abs_error", "sum_rel_abs_error", "summary_path"],
            ascending=[False, True, True, True],
            na_position="last",
        ).reset_index(drop=True)
        unique_df = (
            all_df.sort_values(
                by=["complete_for_table3", "mean_rel_abs_error", "sum_rel_abs_error", "summary_path"],
                ascending=[False, True, True, True],
                na_position="last",
            )
            .drop_duplicates(subset=["summary_sha256", "trace_sha256"])
            .reset_index(drop=True)
        )
    else:
        unique_df = all_df.copy()

    all_csv = output_dir / "all_summary_candidates_ranked.csv"
    unique_csv = output_dir / "unique_summary_candidates_ranked.csv"
    report_md = output_dir / "fig5_table3_candidate_report.md"

    all_df.to_csv(all_csv, index=False)
    unique_df.to_csv(unique_csv, index=False)
    write_markdown_report(all_df, unique_df, report_md)

    print(f"Scanned {len(summaries)} summary_full_model.csv files.")
    print(f"Saved ranked candidates to: {all_csv.as_posix()}")
    print(f"Saved unique ranked candidates to: {unique_csv.as_posix()}")
    print(f"Saved markdown report to: {report_md.as_posix()}")


if __name__ == "__main__":
    main()
