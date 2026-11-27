from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from statstudio.core.project import Project, ProjectFileError
from statstudio.io.table_io import TABLE_SUFFIX, TableFileError, load_table


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="statstudio", description="StatStudio launcher and headless runner")
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="Run a Python script headlessly")
    run.add_argument("script", type=Path)
    run.add_argument("--project", type=Path, default=None)
    run.add_argument("--table", type=Path, default=None, help=f"Load a {TABLE_SUFFIX} as `table` and in `_tables`")
    run.add_argument("--save-project", type=Path, default=None)
    run.add_argument("--headless", action="store_true", help="Accepted for compatibility; run is always headless")

    replay = subparsers.add_parser("replay", help="Replay a project's analysis journal headlessly")
    replay.add_argument("project", type=Path)
    replay.add_argument("--save-project", type=Path, default=None)
    replay.add_argument("--headless", action="store_true", help="Accepted for compatibility; replay is always headless")
    replay.add_argument(
        "--trust",
        action="store_true",
        help="Allow replaying journal code embedded in the project file",
    )
    return parser


def _load_project(path: Path | None) -> Project:
    if path is None:
        return Project()
    if path.exists():
        return Project.load(path)
    return Project(name=path.stem, path=path)


def _run(args) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    from statstudio.core import runtime

    try:
        project = _load_project(args.project)
        table = None
        if args.table is not None:
            table = load_table(args.table)
            project.add_table(table)
        output, ok = runtime.run_script_file(project, args.script, table=table)
    except (OSError, ProjectFileError, TableFileError, ValueError) as exc:
        print(f"statstudio: {exc}", file=sys.stderr)
        return 1
    if output:
        print(output)
    if not ok:
        return 1
    if args.save_project is not None:
        try:
            project.save(args.save_project)
        except OSError as exc:
            print(f"statstudio: could not save project: {exc}", file=sys.stderr)
            return 1
    return 0


def _replay(args) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    from statstudio.core import runtime, scripting

    if not args.trust:
        print(
            "statstudio: replaying a project journal can execute arbitrary Python. "
            "Re-run with --trust only for projects you trust.",
            file=sys.stderr,
        )
        return 2
    try:
        project = Project.load(args.project)
        code = scripting.cumulative_script(project, str(args.project))
        namespace = runtime.build_namespace(project)
        output, ok = runtime.execute_code(code, namespace, filename="<journal-replay>", capture_errors=True)
    except (OSError, ProjectFileError, ValueError) as exc:
        print(f"statstudio: {exc}", file=sys.stderr)
        return 1
    if output:
        print(output)
    if not ok:
        return 1
    runtime.sync_tables(project, namespace)
    if args.save_project is not None:
        try:
            project.save(args.save_project)
        except OSError as exc:
            print(f"statstudio: could not save project: {exc}", file=sys.stderr)
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    from statstudio import plugins

    plugins.registry.discover()
    if args.command == "run":
        return _run(args)
    if args.command == "replay":
        return _replay(args)
    from statstudio.app import main as gui_main

    gui_main()
    return 0
