"""Command-line interface: ``nso``."""

from __future__ import annotations

from pathlib import Path

import typer

from nso import __version__, bench

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Neuro-Symbolic Origami")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("bench")
def bench_cmd(
    quick: bool = typer.Option(False, "--quick", help="CI configuration (under 2 minutes)."),
    full: bool = typer.Option(False, "--full", help="Full configuration used for committed results."),
    out: Path = typer.Option(Path("results/mbb.json"), "--out"),
    seed: int = typer.Option(1234, "--seed"),
) -> None:
    """Run the Meaning Budget Benchmark and write an MBB result file."""
    if quick == full:
        raise typer.BadParameter("pass exactly one of --quick or --full")
    bench.write(bench.run(quick=quick, seed=seed), out)
    typer.echo(f"wrote {out}")
