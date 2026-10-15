import typer
from pathlib import Path
from rich.console import Console
from typing import Optional
from pathlib import Path
import typer
from enum import Enum
from .train_ml import train_model

class TrainTask(str, Enum):
    binary = "binary"
    model = "model"

class Classifier(str, Enum):
    gnb = "gnb"
    svm = "svm"
    knn = "knn"
    xgb = "xgb"
    mlp = "mlp"
    all = "all"

console = Console()

def train(
        features: Optional[Path] = typer.Option(
                None,
                "--features", "-f",
                help="Single feature CSV. Use this OR all three pre-split files.",
                exists=True,
                dir_okay=False,
        ),
        train_features: Optional[Path] = typer.Option(
                None,
                "--train-features",
                help="Pre-split training CSV.",
                exists=True,
                dir_okay=False,
        ),
        val_features: Optional[Path] = typer.Option(
                None,
                "--val-features",
                help="Pre-split validation CSV.",
                exists=True,
                dir_okay=False,
        ),
        test_features: Optional[Path] = typer.Option(
                None,
                "--test-features",
                help="Pre-split test CSV.",
                exists=True,
                dir_okay=False,
        ),

        task: TrainTask = typer.Option(
                TrainTask.binary,
                "--task", "-t",
                help="Task to train for: binary(AI vs HUMAN) or model(Model Detection)",
        ),

        # ── Output ─────────────────────────────────────────────────────────────────
        output_dir: Path = typer.Option(
                Path("generated_models"),
                "--output", "-o",
                help="Directory to save trained model and label encoder",
        ),

        classifier: str = typer.Option(
                "all",
                "--classifier", "-c",
                help="Classifier(s) to use: gnb, svm, knn, xgb, mlp, all — comma-separated e.g. xgb,svm",
                ),

        test_size: float = typer.Option(
                0.15,
                "--test-size",
                help="Fraction of data to use for test set (default: 0.15)",
                min=0.05, max=0.4,
        ),

        val_size: float = typer.Option(
                0.15,
                "--val-size",
                help="Fraction of data to use for validation set (default: 0.15)",
                min=0.05, max=0.4,
        ),

        # ── Options ────────────────────────────────────────────────────────────────
        cross_validate: bool = typer.Option(
                True,
                "--cv/--no-cv",
                help="Run 5-fold cross-validation on training set",
        ),

        save_all: bool = typer.Option(
                False,
                "--save-all",
                help="Save all classifiers, not just the best one",
        ),

        prefix: str = typer.Option(
            "",
            "--prefix",
            help="Adds a prefix to the model(s) name to idnetify which was generated"

        )
):
    try:
        classifiers = [Classifier(c.strip().lower()) for c in classifier.split(",")]
    except ValueError as e:
        valid = ", ".join([c.value for c in Classifier])
        console.print(f"[red]Invalid classifier:[/] {e}\n[dim]Valid options: {valid}[/]")
        raise typer.Exit(1)

    # Expand "all"
    if Classifier.all in classifiers:
        classifiers = [c for c in Classifier if c != Classifier.all]
        
    train_model(task.value, features, output_dir, [c.value.upper() for c in classifiers], test_size, val_size, cross_validate, save_all,prefix,train_features,val_features,test_features)