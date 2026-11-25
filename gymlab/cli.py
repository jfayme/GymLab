"""Command-line entry point: ``gymlab <command>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from gymlab.config import config_hash, load_config


def _validate_config(paths: Sequence[str]) -> int:
    status = 0
    for path in paths:
        try:
            config = load_config(path)
        except (ValidationError, ValueError) as exc:
            print(f"INVALID {path}\n{exc}", file=sys.stderr)
            status = 1
            continue
        print(f"ok {path}  hash={config_hash(config)}")
    return status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gymlab")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate-config", help="validate configuration files and print hashes")
    check.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "validate-config":
        return _validate_config(args.paths)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
