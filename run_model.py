from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import arviz as az
import pandas as pd

from model.arima_tools import build_residual_dataframe, choose_common_ar_order, estimate_rho_priors, summarize_arima_by_tree
from model.bayesian_models import sample_model
from model.registry import MODEL_REGISTRY


DEFAULT_PYTHON = Path(r"F:\anaconda\envs\bayes_env\python.exe")
KNOWN_SUBCOMMANDS = {"list-models", "list-workflows", "status", "run-model", "run-workflow"}


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd(),
        Path.cwd().parent,
        Path.cwd().parent.parent,
        here,
        here.parent,
    ]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(config_path: Path | None, root: Path) -> dict[str, Any]:
    if config_path is None:
        candidate = root / "code_publish" / "config" / "default_config.json"
        if candidate.exists():
            config_path = candidate
    if config_path is None or not config_path.exists():
        return {}
    return load_json(config_path)


def load_workflow_registry(root: Path) -> dict[str, Any]:
    registry_path = root / "code_publish" / "config" / "workflow_registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Workflow registry not found: {registry_path}")
    return load_json(registry_path)


def load_params(raw_json: str | None, params_file: Path | None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if params_file is not None:
        params.update(load_json(params_file))
    if raw_json:
        params.update(json.loads(raw_json))
    return params


def artifact_paths(root: Path, spec: dict[str, Any]) -> list[Path]:
    return [root / rel_path for rel_path in spec.get("artifact_checks", [])]


def all_artifacts_exist(root: Path, spec: dict[str, Any]) -> bool:
    paths = artifact_paths(root, spec)
    return bool(paths) and all(path.exists() for path in paths)


def status_section(root: Path, section: dict[str, Any]) -> None:
    for name, spec in section.items():
        state = "ready" if all_artifacts_exist(root, spec) else "missing"
        print(f"{name}: {state}")
        for path in artifact_paths(root, spec):
            marker = "ok" if path.exists() else "missing"
            print(f"  - [{marker}] {path}")


def list_section(section: dict[str, Any]) -> None:
    for name, spec in section.items():
        print(f"{name}: {spec.get('description', '')}")


def execute_model_family(
    *,
    root: Path,
    model_name: str,
    data: Path | None,
    output_dir: Path | None,
    sample: str | None,
    config_path: Path | None,
    params_json: str | None,
    params_file: Path | None,
) -> None:
    config = load_config(config_path, root)
    runtime_config = dict(config.get("runtime", {}))
    data_value = data if data is not None else Path(runtime_config.get("data", "long_data_for_tree.csv"))
    data_path = data_value if data_value.is_absolute() else root / data_value
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    model_config = dict(config.get("models", {}).get(model_name, {}))
    params = {k: v for k, v in model_config.items() if k not in {"kind", "priors"}}
    params.update(load_params(params_json, params_file))
    if "priors" in model_config and "priors" not in params:
        params["priors"] = model_config["priors"]

    output_root = Path(runtime_config.get("output_root", "code_publish/output/model_runs"))
    target_dir = output_dir or (root / output_root / model_name)
    target_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path).dropna(subset=["Diameter"]).copy()
    df["Sample_idx"] = pd.Categorical(df["Sample"]).codes
    time = df["Time"].to_numpy(dtype=float)
    diameter = df["Diameter"].to_numpy(dtype=float)
    sample_idx = df["Sample_idx"].to_numpy(dtype=int)
    n_samples = int(df["Sample_idx"].nunique())

    spec = MODEL_REGISTRY[model_name]
    if spec.kind == "deterministic":
        if model_name == "candidate_screen":
            rows = []
            for _, tree_df in df.groupby("Sample", sort=False):
                for result in spec.entry(tree_df):  # type: ignore[misc]
                    rows.append(
                        {
                            "Sample": result.sample,
                            "Model": result.model,
                            "R2": result.r2,
                            "RMSE": result.rmse,
                            "status": result.status,
                            **result.params,
                        }
                    )
            out_df = pd.DataFrame(rows)
            csv_path = target_dir / "candidate_screen.csv"
            md_path = target_dir / "candidate_screen.md"
            out_df.to_csv(csv_path, index=False)
            md_path.write_text(
                "\n".join(
                    [
                        "# Candidate Screen",
                        "",
                        f"- Source: `{data_path.as_posix()}`",
                        f"- Output: `{csv_path.as_posix()}`",
                        "",
                        out_df.head(20).to_markdown(index=False) if not out_df.empty else "_No rows_",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            return

        rows = []
        subset = df if sample is None else df[df["Sample"] == sample]
        for _, tree_df in subset.groupby("Sample", sort=False):
            result = spec.entry(tree_df.sort_values("Time"))  # type: ignore[misc]
            rows.append(
                {
                    "Sample": result.sample,
                    "Model": result.model,
                    "R2": result.r2,
                    "RMSE": result.rmse,
                    "status": result.status,
                    **result.params,
                }
            )
        out_df = pd.DataFrame(rows)
        out_df.to_csv(target_dir / "tree_vb.csv", index=False)
        return

    sample_kwargs = {
        "draws": int(params.get("draws", 1000)),
        "tune": int(params.get("tune", 1000)),
        "chains": int(params.get("chains", 4)),
        "target_accept": float(params.get("target_accept", 0.95)),
    }
    priors = params.get("priors") if spec.supports_priors else None

    model_kwargs: dict[str, Any] = {}
    arima_cfg = dict(model_config.get("arima", {}))
    if model_name == "bayes_full" and arima_cfg.get("enabled", False):
        source_name = str(arima_cfg.get("source_model", "bayes_alpha"))
        if source_name not in MODEL_REGISTRY:
            raise KeyError(f"Unknown ARIMA source model: {source_name}")
        if source_name == model_name:
            raise ValueError("ARIMA source model cannot be the same as the target full model.")

        source_spec = MODEL_REGISTRY[source_name]
        if source_spec.kind != "bayesian":
            raise ValueError("ARIMA source model must be Bayesian so residuals can be reconstructed from posterior mu.")

        source_cfg = dict(config.get("models", {}).get(source_name, {}))
        source_priors = source_cfg.get("priors", {})
        source_params = {
            "draws": int(source_cfg.get("draws", 1000)),
            "tune": int(source_cfg.get("tune", 1000)),
            "chains": int(source_cfg.get("chains", 4)),
            "target_accept": float(source_cfg.get("target_accept", 0.95)),
        }
        source_output_dir = target_dir / "_arima_source"
        source_output_dir.mkdir(parents=True, exist_ok=True)
        source_trace = sample_model(
            source_spec.entry,
            time,
            diameter,
            sample_idx,
            n_samples,
            priors=source_priors,
            model_kwargs={},
            **source_params,
        )
        source_trace.to_netcdf(source_output_dir / f"{source_name}.nc")

        mu_mean = source_trace.posterior["mu"].mean(dim=("chain", "draw")).values
        residual_df = build_residual_dataframe(df, diameter - mu_mean)
        arima_summary = summarize_arima_by_tree(
            residual_df,
            max_p=int(arima_cfg.get("max_p", 2)),
            max_q=int(arima_cfg.get("max_q", 2)),
        )
        arima_summary.to_csv(target_dir / "arima_order_selection.csv", index=False)

        ar_order = choose_common_ar_order(
            arima_summary,
            default=2,
            strategy=str(arima_cfg.get("selection", "mode")),
        )
        rho_means, rho_sds = estimate_rho_priors(arima_summary, ar_order)
        if not rho_means:
            rho_means = [0.270, 0.126][:ar_order]
            rho_sds = [0.475, 0.345][:ar_order]
        model_kwargs = {
            "ar_order": ar_order,
            "rho_means": rho_means,
            "rho_sds": rho_sds,
        }
        (target_dir / "arima_order_selection.md").write_text(
            "\n".join(
                [
                    "# ARIMA Order Selection",
                    "",
                    f"- Source model: `{source_name}`",
                    f"- Selected AR order: `{ar_order}`",
                    f"- Selection strategy: `{arima_cfg.get('selection', 'mode')}`",
                    "",
                    arima_summary.to_markdown(index=False) if not arima_summary.empty else "_No ARIMA rows were produced._",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    elif model_name == "bayes_full":
        model_kwargs = {"ar_order": 2}

    trace = sample_model(
        spec.entry,
        time,
        diameter,
        sample_idx,
        n_samples,
        priors=priors,
        model_kwargs=model_kwargs,
        **sample_kwargs,
    )
    trace_path = target_dir / f"{model_name}.nc"
    trace.to_netcdf(trace_path)
    summary = az.summary(trace, round_to=6).reset_index().rename(columns={"index": "parameter"})
    summary.to_csv(target_dir / f"{model_name}_summary.csv", index=False)


def run_workflow(
    *,
    root: Path,
    registry: dict[str, Any],
    name: str,
    python_exec: Path,
    dry_run: bool,
    extra_args: list[str],
) -> int:
    workflows = registry.get("workflows", {})
    if name not in workflows:
        raise KeyError(f"Unknown workflow: {name}")
    spec = workflows[name]
    command = [str(python_exec), str(root / spec["script"])]
    command.extend(extra_args)
    print(" ".join(command))
    if dry_run:
        return 0
    completed = subprocess.run(command, cwd=str(root))
    return int(completed.returncode)


def build_legacy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Route 2 legacy model-family entry point.")
    parser.add_argument("--data", type=Path, default=None, help="Optional data path. Falls back to config runtime.data.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY.keys()), help="Model family to run.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample", type=str, default=None, help="Optional tree sample name for single-tree fits.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file with defaults.")
    parser.add_argument("--params-json", type=str, default=None, help="JSON string with model parameters.")
    parser.add_argument("--params-file", type=Path, default=None, help="JSON file with model parameters.")
    return parser


def build_route_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Route 2: configurable model training, validation, prediction, and workflow execution."
    )
    parser.add_argument(
        "--python-exec",
        type=Path,
        default=DEFAULT_PYTHON,
        help="Python executable used for workflow scripts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-models", help="List configurable model families.")
    subparsers.add_parser("list-workflows", help="List preserved workflow scripts.")

    status_parser = subparsers.add_parser("status", help="Check bundled example artifacts.")
    status_parser.add_argument("section", choices=["models", "workflows"])

    run_model_parser = subparsers.add_parser("run-model", help="Run one configurable model family.")
    run_model_parser.add_argument("--name", required=True, choices=sorted(MODEL_REGISTRY.keys()))
    run_model_parser.add_argument("--data", type=Path, default=None)
    run_model_parser.add_argument("--output-dir", type=Path, default=None)
    run_model_parser.add_argument("--sample", type=str, default=None)
    run_model_parser.add_argument("--config", type=Path, default=None)
    run_model_parser.add_argument("--params-json", type=str, default=None)
    run_model_parser.add_argument("--params-file", type=Path, default=None)

    run_workflow_parser = subparsers.add_parser("run-workflow", help="Run one preserved original-style workflow script.")
    run_workflow_parser.add_argument("--name", required=True)
    run_workflow_parser.add_argument("--dry-run", action="store_true")
    run_workflow_parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = resolve_project_root()
    registry = load_workflow_registry(root)

    if argv and argv[0] not in KNOWN_SUBCOMMANDS:
        legacy_args = build_legacy_parser().parse_args(argv)
        execute_model_family(
            root=root,
            model_name=legacy_args.model,
            data=legacy_args.data,
            output_dir=legacy_args.output_dir,
            sample=legacy_args.sample,
            config_path=legacy_args.config,
            params_json=legacy_args.params_json,
            params_file=legacy_args.params_file,
        )
        return

    args = build_route_parser().parse_args(argv)

    if args.command == "list-models":
        list_section(registry.get("models", {}))
        return
    if args.command == "list-workflows":
        list_section(registry.get("workflows", {}))
        return
    if args.command == "status":
        status_section(root, registry.get(args.section, {}))
        return
    if args.command == "run-model":
        execute_model_family(
            root=root,
            model_name=args.name,
            data=args.data,
            output_dir=args.output_dir,
            sample=args.sample,
            config_path=args.config,
            params_json=args.params_json,
            params_file=args.params_file,
        )
        return
    if args.command == "run-workflow":
        extra_args = args.extra_args
        if extra_args and extra_args[0] == "--":
            extra_args = extra_args[1:]
        raise SystemExit(
            run_workflow(
                root=root,
                registry=registry,
                name=args.name,
                python_exec=args.python_exec,
                dry_run=args.dry_run,
                extra_args=extra_args,
            )
        )


if __name__ == "__main__":
    main(sys.argv[1:])
