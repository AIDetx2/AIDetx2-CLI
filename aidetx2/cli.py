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

""" @app.callback()
def main(ctx: typer.Context):
    Initialize AIDetx2.

    registry = ModelRegistry()
    registry.load_all()

    ctx.obj = registry """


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