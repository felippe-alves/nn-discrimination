"""CLI entrypoints for the separate LLM simulator."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence, TextIO

from llm_sim.commands import calibrate, finalize, monitor, resume, run, summary, validate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm_runner.py")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command_name in ("run", "resume", "validate", "summary", "finalize", "calibrate", "monitor"):
        command_parser = subparsers.add_parser(command_name)
        command_parser.add_argument("--manifest", required=True, help="Path to an LLM manifest TOML file.")
    return parser


def run_command(argv: Sequence[str], *, output: TextIO = sys.stdout, error: TextIO = sys.stderr) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv))
    try:
        if args.command == "run":
            return run.run(args.manifest, output=output)
        if args.command == "resume":
            return resume.run(args.manifest, output=output)
        if args.command == "validate":
            return validate.run(args.manifest, output=output)
        if args.command == "summary":
            return summary.run(args.manifest, output=output)
        if args.command == "finalize":
            return finalize.run(args.manifest, output=output)
        if args.command == "calibrate":
            return calibrate.run(args.manifest, output=output)
        if args.command == "monitor":
            return monitor.run(args.manifest, output=output)
    except Exception as exc:
        print(exc, file=error)
        return 1
    parser.error(f"unknown command {args.command!r}")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    return run_command(sys.argv[1:] if argv is None else argv)
