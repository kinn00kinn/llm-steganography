"""Command-line entry point for the staged implementation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from lsteg import __version__
from lsteg.payload import KeyManagementError, create_master_key_file


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI without executing a command."""
    parser = argparse.ArgumentParser(
        prog="steg",
        description="Shared key management. Run start-chat.cmd for chat encoding and decoding.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    keygen = commands.add_parser(
        "keygen",
        help="Generate a shared master key.",
        description="Generate a versioned 256-bit master-key file without overwriting it.",
    )
    keygen.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("lsteg.key"),
        metavar="PATH",
        help="Key file to create (default: lsteg.key).",
    )
    keygen.set_defaults(handler=_keygen)
    return parser


def _keygen(args: argparse.Namespace) -> int:
    output = Path(args.output)
    try:
        created = create_master_key_file(output)
    except KeyManagementError as error:
        print(f"steg keygen: {error}", file=sys.stderr)
        return 1
    print(f"Created master key file: {created}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover - console scripts call main directly
    raise SystemExit(main())
