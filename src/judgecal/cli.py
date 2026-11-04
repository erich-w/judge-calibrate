"""Command-line interface (``judgecal``)."""

from __future__ import annotations

import typer

from judgecal import __version__

app = typer.Typer(add_completion=False, help="How much should you trust your LLM judge?")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


def main() -> None:
    app()
