import typer
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from typing import Optional
from enum import Enum

from aidetx2.utils.load_text import load_text
from aidetx2.utils.preprocessing import clean_text

from .detector import Detector


class Task(str, Enum):
    binary = "binary"
    model = "model"
    binarymodel = "binary/model"


class Method(str, Enum):
    machinelearnig = "ml"
    deeplearning = "dl"


class Window_Type(str, Enum):
    words = "words"
    chars = "chars"

console = Console()

HYBRID_LOW = 0.35
HYBRID_HIGH = 0.65


def _get_detection_label(prob_ai: float) -> tuple[str, str]:
    """Return the display label and colour for hybrid detection."""
    if prob_ai < HYBRID_LOW:
        return "Human", "green"
    elif prob_ai > HYBRID_HIGH:
        return "AI", "red"
    return "Hybrid", "yellow"


def _print_features(
    features: dict,
    block_index: int,
    output_console: Console = console,
):
    table = Table(
        title=f"[bold]Block {block_index} Features[/]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan",
    )

    table.add_column("Feature", width=30)
    table.add_column("Value", width=20, justify="right")

    for name, value in features.items():
        if isinstance(value, float):
            table.add_row(name, f"{value:.6f}")
        else:
            table.add_row(name, str(value))

    output_console.print(table)


def _render_detection_result(
    result: dict,
    task: Task,
    window: Window_Type,
    show_features: bool,
    output_console: Console = console,
):
    """
    Render the complete detection result.

    This is used both for normal terminal output and for
    batch output files.
    """

    # ── Overall result ────────────────────────────────────────────────────────

    label = result["label"]

    label = result["label"]

    if task in (Task.binary, Task.binarymodel):
        label_str, label_color = _get_detection_label(
            result["prob_ai"]
        )
    else:
        label_str = "AI"
        label_color = "red"

    if task == Task.binary:

        prob_ai = result["prob_ai"]
        prob_human = result["prob_human"]

        summary = (
            f"[bold {label_color}]{label_str}[/]\n"
            f"[red]P(AI):[/]    [bold red]{prob_ai:.2%}[/]\n"
            f"[green]P(Human):[/] [bold green]{prob_human:.2%}[/]"
        )

    elif task == Task.model:

        model_detected = result["model_detected"]
        model_probability = result["model_probability"]

        summary = (
            f"[bold magenta]{model_detected}[/]  "
            f"[cyan]{model_probability:.2%}[/] confidence"
        )

    elif task == Task.binarymodel:

        prob_ai = result["prob_ai"]
        prob_human = result["prob_human"]
        model_detected = result["model_detected"]
        model_probability = result["model_probability"]

        summary = (
            f"[bold {label_color}]{label_str}[/]\n"
            f"[red]P(AI):[/]    [bold red]{prob_ai:.2%}[/]\n"
            f"[green]P(Human):[/] [bold green]{prob_human:.2%}[/]"
        )

        if model_detected:
            summary += (
                f"\n[cyan]Model:[/] [bold yellow]{model_detected}[/]  "
                f"[yellow]{model_probability:.2%}[/] confidence"
            )

    output_console.print(
        Panel(
            summary,
            title="[bold]Detection Result[/]",
            expand=False,
        )
    )

    # ── Window configuration ─────────────────────────────────────────────────

    if "blocks" in result and result["blocks"]:

        blocks = result["blocks"]
        block_size = result["window_size"]
        stride_value = result["stride"]

        output_console.print(
            Panel(
                f"[cyan]Type:[/]    [bold]{window.value}[/]\n"
                f"[cyan]Size:[/]    [bold]{block_size}[/] {window.value}\n"
                f"[cyan]Stride:[/]  [bold]{stride_value}[/] {window.value}\n"
                f"[cyan]Blocks:[/]  [bold]{len(blocks)}[/]",
                title="[bold]Window Configuration[/]",
                expand=False,
            )
        )

    # ── Blocks table ─────────────────────────────────────────────────────────

    if "blocks" in result and result["blocks"]:

        table = Table(
            title="Window Blocks",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold cyan",
        )

        table.add_column(
            "#",
            style="dim",
            width=4,
            justify="right",
        )

        table.add_column(
            "Start",
            style="cyan",
            width=8,
            justify="right",
        )

        table.add_column(
            "End",
            style="cyan",
            width=8,
            justify="right",
        )

        table.add_column(
            "Label",
            width=10,
            justify="center",
        )

        show_binary_probabilities = task != Task.model

        if show_binary_probabilities:
            table.add_column(
                "P(AI)",
                width=10,
                justify="right",
            )

            table.add_column(
                "P(Human)",
                width=10,
                justify="right",
            )

        # Add model columns only when relevant
        show_model_col = task in (
            Task.model,
            Task.binarymodel,
        )

        if show_model_col:
            table.add_column(
                "Model",
                width=12,
                justify="center",
            )

            table.add_column(
                "Model Score",
                width=10,
                justify="right",
            )

        
        confidence_title = (
            "Model Confidence"
            if task == Task.model
            else "Confidence"
        )

        table.add_column(
            confidence_title,
            width=30,
        )

        for i, block in enumerate(result["blocks"], 1):

            prob_ai = block["prob_ai"]
            prob_human = block["prob_human"]

            blabel = block["label"]


            if task == Task.model:
                # Model attribution assumes AI-generated text.
                blabel_str = "AI"
                color = "red"
                confidence = block.get("model_probability") or 0.0
                bar_color = "magenta"

            else:
                # Apply three-way classification to binary and hybrid tasks.
                blabel_str, color = _get_detection_label(prob_ai)

                # Length represents confidence in the binary prediction.
                confidence = max(prob_ai, prob_human)

                # Colour matches the displayed classification.
                bar_color = color

            filled = max(0, min(20, int(confidence * 20)))

            bar = (
                f"[{bar_color}]{'█' * filled}[/]"
                f"[dim]{'░' * (20 - filled)}[/]"
            )

            row = [
                str(i),
                str(block["start"]),
                str(block["end"]),
                f"[bold {color}]{blabel_str}[/]",
            ]

            if show_binary_probabilities:
                row.extend([
                    f"{prob_ai:.2%}",
                    f"{prob_human:.2%}",
                ])

            if show_model_col:

                model_label = (
                    block.get("model_detected")
                    or "-"
                )

                model_score = block.get(
                    "model_probability"
                )

                row.append(
                    f"[bold magenta]{model_label}[/]"
                )

                row.append(
                    f"{model_score:.2%}"
                    if model_score is not None
                    else "-"
                )

            row.append(bar)

            table.add_row(*row)

        output_console.print(table)

    # ── Features tables ──────────────────────────────────────────────────────

    if (
        show_features
        and "blocks" in result
        and result["blocks"]
    ):

        for i, block in enumerate(
            result["blocks"],
            1,
        ):

            if "features" in block:

                _print_features(
                    block["features"],
                    i,
                    output_console,
                )


def _validate_custom_model_options(
    model_path: Optional[Path],
    feature_order_path: Optional[Path],
):
    """
    Validate --model and --feature-order arguments.
    """

    if (
        model_path is not None
        and feature_order_path is None
    ):
        console.print(
            "[red]--feature-order is required "
            "when using --model[/]"
        )
        raise typer.Exit(1)

    if (
        feature_order_path is not None
        and model_path is None
    ):
        console.print(
            "[red]--model is required "
            "when using --feature-order[/]"
        )
        raise typer.Exit(1)

    if (
        model_path is not None
        and not model_path.exists()
    ):
        console.print(
            f"[red]Model file not found:[/] "
            f"{model_path}"
        )
        raise typer.Exit(1)

    if (
        feature_order_path is not None
        and not feature_order_path.exists()
    ):
        console.print(
            f"[red]Feature order file not found:[/] "
            f"{feature_order_path}"
        )
        raise typer.Exit(1)


def _process_file(
    file: Path,
    detector: Detector,
    task: Task,
    method: Method,
    window: Window_Type,
    size: Optional[int],
    stride: Optional[int],
    show_features: bool,
    output_console: Console,
):
    """
    Process one file using the same detection logic as
    the normal single-file command.
    """

    text = load_text(file)

    text_cleaned = clean_text(text)

    result = detector.detect(
        text=text_cleaned,
        task=task.value,
        method=method.value,
        window=window.value,
        block_size=size,
        stride=stride,
    )

    # Print the filename at the beginning of the report.
    output_console.print(
        Panel(
            f"[bold]{file.name}[/]\n"
            f"[cyan]Path:[/] {file}",
            title="[bold]Input File[/]",
            expand=False,
        )
    )

    _render_detection_result(
        result=result,
        task=task,
        window=window,
        show_features=show_features,
        output_console=output_console,
    )

    return result


def _get_supported_files(folder: Path):
    """
    Return files that can be processed by load_text().

    Adjust the extensions here if your load_text() supports
    additional formats.
    """

    supported_extensions = {
        ".txt",
        ".pdf",
        ".docx",
    }

    files = [
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in supported_extensions
    ]

    return sorted(files)


def _process_folder(
    folder: Path,
    detector: Detector,
    task: Task,
    method: Method,
    window: Window_Type,
    size: Optional[int],
    stride: Optional[int],
    show_features: bool,
    output_dir: Path,
):
    """
    Process all supported files in a folder.

    Each input file receives its own .txt report containing
    the same information normally printed by the CLI.
    """

    files = _get_supported_files(folder)

    if not files:
        console.print(
            f"[yellow]No supported files found "
            f"in:[/] {folder}"
        )
        return

    # Create output directory.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    console.print(
        Panel(
            f"[cyan]Input folder:[/] {folder}\n"
            f"[cyan]Output folder:[/] {output_dir}\n"
            f"[cyan]Files:[/] [bold]{len(files)}[/]\n"
            f"[cyan]Task:[/] [bold]{task.value}[/]\n"
            f"[cyan]Method:[/] [bold]{method.value}[/]\n"
            f"[cyan]Window:[/] [bold]{window.value}[/]",
            title="[bold]Batch Processing[/]",
            expand=False,
        )
    )

    successful = 0
    failed = 0

    for index, file in enumerate(files, 1):

        console.print(
            f"[cyan][{index}/{len(files)}][/] "
            f"Processing [bold]{file.name}[/]..."
        )

        # Keep the original extension and append .txt.
        #
        # Example:
        #   paper.pdf -> paper.pdf.txt
        #
        # This avoids collisions between files with
        # the same stem but different extensions.
        output_file = output_dir / f"{file.name}.txt"

        try:

            with output_file.open(
                "w",
                encoding="utf-8",
            ) as report:

                file_console = Console(
                    file=report,
                    force_terminal=False,
                    color_system=None,
                    width=120,
                )

                _process_file(
                    file=file,
                    detector=detector,
                    task=task,
                    method=method,
                    window=window,
                    size=size,
                    stride=stride,
                    show_features=show_features,
                    output_console=file_console,
                )

            successful += 1

            console.print(
                f"  [green]✓[/] Saved: "
                f"{output_file}"
            )

        except Exception as exc:

            failed += 1

            console.print(
                f"  [red]✗[/] Failed: "
                f"{file.name}"
            )

            console.print(
                f"    [red]{exc}[/]"
            )

    console.print()

    console.print(
        Panel(
            f"[green]Successful:[/] {successful}\n"
            f"[red]Failed:[/]     {failed}\n"
            f"[cyan]Total:[/]      {len(files)}\n"
            f"[cyan]Results:[/]    {output_dir}",
            title="[bold]Batch Processing Complete[/]",
            expand=False,
        )
    )


def detect(
    file: Optional[Path] = typer.Argument(
        None,
        exists=True,
    ),

    task: Task = typer.Option(
        Task.binary,
        help="Detection task",
    ),

    method: Method = typer.Option(
        Method.machinelearnig,
        help="Choose type of model methodology",
    ),

    window: Window_Type = typer.Option(
        Window_Type.words,
        help="Choose type of window of words or chars",
    ),

    size: Optional[int] = typer.Option(
        None,
        help="Sliding window size",
    ),

    stride: Optional[int] = typer.Option(
        None,
        help="Sliding window stride",
    ),

    show_features: bool = typer.Option(
        False,
        "--features",
        help="Show extracted features for each block",
        is_flag=True,
    ),

    model_path: Optional[Path] = typer.Option(
        None,
        "--model",
        help="Path to a custom trained model .joblib",
    ),

    feature_order_path: Optional[Path] = typer.Option(
        None,
        "--feature-order",
        help="Path to feature order .json matching the custom model",
    ),

    folder: Optional[Path] = typer.Option(
        None,
        "--folder",
        "-d",
        help="Process all supported files in a folder",
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),

    output_dir: Path = typer.Option(
        Path("batch_results"),
        "--output",
        "-o",
        help="Directory where batch result files are saved",
    ),
):
    """
    Detect AI-generated text in a single file or process
    all supported files in a folder.

    Single file:
        aidetx2 detect document.txt

    Batch:
        aidetx2 detect --folder ./documents

    Batch with custom output directory:
        aidetx2 detect --folder ./documents --output ./results
    """

    # ── Validate input mode ───────────────────────────────────────────────────

    if file is None and folder is None:
        console.print(
            "[red]Provide either a file or "
            "--folder.[/]"
        )
        raise typer.Exit(1)

    if file is not None and folder is not None:
        console.print(
            "[red]Provide either a file or "
            "--folder, not both.[/]"
        )
        raise typer.Exit(1)

    # ── Validate custom model arguments ───────────────────────────────────────

    _validate_custom_model_options(
        model_path=model_path,
        feature_order_path=feature_order_path,
    )


    if model_path is not None:
        if method.value != "ml":
            console.print(
                "[red]Custom .joblib models are only supported "
                "with --method ml.[/]"
            )
            raise typer.Exit(1)

        if task.value == "binary/model":
            console.print(
                "[red]Custom models are not supported with "
                "--task binary/model yet. Use --task binary "
                "or --task model instead.[/]"
            )
            raise typer.Exit(1)



    # Validate feature extraction options
    if show_features and method != Method.machinelearnig:
        console.print(
            "[red]The --features option is only "
            "available with --method ml.[/]"
        )
        raise typer.Exit(1)

    # ── Create detector ONCE ──────────────────────────────────────────────────
    #
    # This is especially important for DL models.
    # BERT should be loaded once and reused for all files.

    detector = Detector(
        method=method.value,
        task=task.value,
        model_path=model_path,
        feature_order_path=feature_order_path,
    )

    # ── Single-file mode ──────────────────────────────────────────────────────

    if file is not None:

        _process_file(
            file=file,
            detector=detector,
            task=task,
            method=method,
            window=window,
            size=size,
            stride=stride,
            show_features=show_features,
            output_console=console,
        )

        return

    # ── Batch mode ────────────────────────────────────────────────────────────

    _process_folder(
        folder=folder,
        detector=detector,
        task=task,
        method=method,
        window=window,
        size=size,
        stride=stride,
        show_features=show_features,
        output_dir=output_dir,
    )