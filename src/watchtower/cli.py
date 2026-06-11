"""Unified `watchtower` command-line entry point."""

from __future__ import annotations

import click

from watchtower.bench import main as bench_cmd
from watchtower.serve import main as serve_cmd


@click.group()
def main() -> None:
    """WatchTower CLI: serve, bench."""


main.add_command(serve_cmd, name="serve")
main.add_command(bench_cmd, name="bench")


if __name__ == "__main__":
    main()
