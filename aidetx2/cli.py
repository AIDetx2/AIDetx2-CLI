# AIDetx2 - CLI for AI-generated text detection.
# Copyright (C) 2026 Diogo Silva
# Licensed under the GNU GPL-3.0-or-later.
# See the LICENSE file for details.

import typer
from aidetx2.commands.detect import detect
from aidetx2.commands.list_models import list_models
from aidetx2.commands.train import train
from aidetx2.models.model_registry import ModelRegistry


app = typer.Typer(
    name="aidext",
    help="AIDext AI-generated text detection toolkit",
    no_args_is_help=True,
)

app.command(
    name="detect"
)(detect)

app.command(
    name="list_models"
)(list_models)

app.command(
    name="train"
)(train)

if __name__ == "__main__":
    app()