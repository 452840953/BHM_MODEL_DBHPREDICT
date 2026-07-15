from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_PYTHON = Path(r"F:\anaconda\envs\bayes_env\python.exe")


def resolve_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd(), Path.cwd().parent, here, here.parent]
    for candidate in candidates:
        if (candidate / "long_data_for_tree.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing long_data_for_tree.csv")


def load_registry(root: Path) -> dict[str, Any]:
    config_path = root / "code_publish" / "config" / "reproduce_registry.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Reproduction registry not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def as_paths(root: Path, rel_paths: list[str]) -> list[Path]:
    return [root / rel_path for rel_path in rel_paths]


def format_status(paths: list[Path]) -> tuple[str, list[str]]:
    ready = all(path.exists() for path in paths) if paths else False
    lines = []
    for path in paths:
        marker = "ok" if path.exists() else "missing"
        lines.append(f"  - [{marker}] {path}")
    return ("ready" if ready else "missing"), lines


def build_command(root: Path, spec: dict[str, Any], python_exec: Path, extra_args: list[str]) -> list[str]:
    command = [str(python_exec), str(root / spec["script"])]
    command.extend(spec.get("command_args", []))
    command.extend(extra_args)
    return command


def run_command(root: Path, command: list[str], dry_run: bool) -> int:
    print(" ".join(command))
    if dry_run:
        return 0
    completed = subprocess.run(command, cwd=str(root))
    return int(completed.returncode)


def list_figures(registry: dict[str, Any]) -> None:
    for name, spec in registry.get("figures", {}).items():
        print(f"{name}: {spec.get('description', '')}")


def status_figures(root: Path, registry: dict[str, Any]) -> None:
    for name, spec in registry.get("figures", {}).items():
        required_inputs = as_paths(root, spec.get("required_inputs", []))
        artifacts = as_paths(root, spec.get("artifact_checks", []))
        input_state, input_lines = format_status(required_inputs)
        artifact_state, artifact_lines = format_status(artifacts)
        overall = "ready" if input_state == "ready" else "missing_inputs"
        if artifact_state != "ready" and overall == "ready":
            overall = "needs_render"
        print(f"{name}: {overall}")
        print(" inputs:")
        for line in input_lines:
            print(line)
        print(" outputs:")
        for line in artifact_lines:
            print(line)


def run_one(root: Path, registry: dict[str, Any], name: str, python_exec: Path, dry_run: bool, extra_args: list[str]) -> int:
    figures = registry.get("figures", {})
    if name not in figures:
        raise KeyError(f"Unknown figure task: {name}")
    spec = figures[name]
    required_inputs = as_paths(root, spec.get("required_inputs", []))
    missing = [path for path in required_inputs if not path.exists()]
    if missing:
        lines = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required inputs for {name}:\n{lines}")
    command = build_command(root, spec, python_exec, extra_args)
    return run_command(root, command, dry_run)


def run_all(root: Path, registry: dict[str, Any], python_exec: Path, dry_run: bool) -> int:
    for name in registry.get("figures", {}):
        status = run_one(root, registry, name, python_exec, dry_run, [])
        if status != 0:
            return status
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Route 1: reproduce paper figures from bundled weights and result tables."
    )
    parser.add_argument(
        "--python-exec",
        type=Path,
        default=DEFAULT_PYTHON,
        help="Python executable used to launch figure scripts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List supported paper figures.")
    subparsers.add_parser("status", help="Check bundled inputs and figure outputs.")

    run_parser = subparsers.add_parser("run", help="Render one paper figure.")
    run_parser.add_argument("--name", required=True)
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("extra_args", nargs=argparse.REMAINDER)

    run_all_parser = subparsers.add_parser("run-all", help="Render all supported paper figures.")
    run_all_parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)

    root = resolve_project_root()
    registry = load_registry(root)
    python_exec = args.python_exec

    if args.command == "list":
        list_figures(registry)
        return
    if args.command == "status":
        status_figures(root, registry)
        return
    if args.command == "run":
        extra_args = args.extra_args
        if extra_args and extra_args[0] == "--":
            extra_args = extra_args[1:]
        raise SystemExit(run_one(root, registry, args.name, python_exec, args.dry_run, extra_args))
    if args.command == "run-all":
        raise SystemExit(run_all(root, registry, python_exec, args.dry_run))


if __name__ == "__main__":
    main(sys.argv[1:])
