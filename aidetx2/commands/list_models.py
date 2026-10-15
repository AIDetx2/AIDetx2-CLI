import typer
from rich.table import Table
from rich import box
from rich.console import Console

console = Console()

MODELS = {
    "binary": {
        "ml": {
            "description": "Classifies text as Human or AI written",
            "methodology": "Machine Learning (XGBoost)",
            "output":      "Human / AI + confidence + blocks statistics + features",
            "status":      "available",
        },
        "dl": {
            "description": "Classifies text as Human or AI written",
            "methodology": "Deep Learning (BERT based)",
            "output":      "Human / AI + confidence + blocks statistics",
            "status":      "available",
        },
    },
    "model": {
        "ml": {
            "description": "Identifies which AI model generated the text",
            "methodology": "Machine Learning (XGBoost / MLP)",
            "output":      "GPT / LLaMA / DeepSeek / Mistral7B / Mistral Nemo + confidence + block statistics + features",
            "status":      "available",
        },
        "dl": {
            "description": "Identifies which AI model generated the text",
            "methodology": "Deep Learning (Transformer-based)",
            "output":      "GPT / LLaMA / DeepSeek / Mistral7B / Mistral Nemo + confidence",
            "status":      "available",
        },
    },
    "binary/model": {
        "ml": {
            "description": "Detects Human/AI, then identifies the source model if AI",
            "methodology": "Machine Learning pipeline (binary → model detection)",
            "output":      "Human / AI + model name + dual confidence",
            "status":      "available",
        },
        "dl": {
            "description": "Detects Human/AI, then identifies the source model if AI",
            "methodology": "Deep Learning pipeline (binary → model detection)",
            "output":      "Human / AI + model name + dual confidence",
            "status":      "available",
        },
    },
}

STATUS_STYLE = {
    "available":   ("green",  "✓ Available"),
    "coming soon": ("yellow", "⧖ Coming soon"),
}


FEATURE_GROUPS = {
    "Information Theory and Compression": {
        "compression_ratio_1": (
            "Ratio of compressed to original UTF-8 text size using Zstandard."
        ),
        "perplexity_1": (
            "Lightweight approximation of text predictability derived from "
            "the compression ratio."
        ),
        "ncd_human": (
            "Normalized Compression Distance between the text and the "
            "human reference corpus."
        ),
        "ncd_ai": (
            "Normalized Compression Distance between the text and the "
            "AI reference corpus."
        ),
        "ncd_diff": (
            "Difference between human and AI NCD scores."
        ),
        "ncsd_human": (
            "Normalized Conditional Sufficient Distance to the human "
            "reference corpus; lower values indicate a better fit."
        ),
        "ncsd_ai": (
            "Normalized Conditional Sufficient Distance to the AI "
            "reference corpus; lower values indicate a better fit."
        ),
        "ncsd_diff": (
            "Difference between human and AI NCSD scores."
        ),
        "shannon_entropy": (
            "Character-level Shannon entropy measuring uncertainty in "
            "the character distribution."
        ),
        "entropy_ratio_1": (
            "Ratio between compression-based entropy and character-level "
            "Shannon entropy."
        ),
    },

    "Lexical and Vocabulary": {
        "lexical_richness": (
            "Ratio of unique words to total words, measuring vocabulary diversity."
        ),
        "lexical_density": (
            "Proportion of content words relative to all words."
        ),
        "uncommon_word_ratio": (
            "Proportion of words whose frequency in an English-language "
            "corpus falls below a predefined threshold."
        ),
        "hapax_ratio": (
            "Proportion of words occurring exactly once in the text."
        ),
        "vocabulary_richness_per100": (
            "Number of unique words among the first 100 words, or all words "
            "if the text is shorter."
        ),
    },

    "Structural and Repetition": {
        "avg_sentence_length": (
            "Average number of words per sentence."
        ),
        "sentence_length_variance": (
            "Variance in the number of words per sentence."
        ),
        "punctuation_density": (
            "Ratio of punctuation characters to total characters."
        ),
        "repetition_rate": (
            "Proportion of word occurrences belonging to words that appear "
            "more than once."
        ),
        "bigram_repetition_rate": (
            "Proportion of consecutive word pairs involved in repeated "
            "bigram patterns."
        ),
        "burstiness": (
            "Variability in the distances between consecutive occurrences "
            "of repeated words."
        ),
    },

    "Readability": {
        "flesch_reading_ease": (
            "Readability score based on sentence length and syllable count; "
            "higher values indicate easier text."
        ),
        "gunning_fog": (
            "Estimates the years of formal education needed to understand "
            "a text; higher values indicate greater difficulty."
        ),
        "smog_index": (
            "Estimates the education level required to understand a text, "
            "primarily using polysyllabic word frequency."
        ),
    },
}


def list_models(
    ml: bool = typer.Option(False, "--ml", help="Show only Machine Learning models"),
    dl: bool = typer.Option(False, "--dl", help="Show only Deep Learning models"),
    features: bool = typer.Option(
        False, "--features", help="Show extracted features and descriptions"
    ),
):
    if features:
        list_features()
        return
    # If neither flag is set, show both (default behavior)
    show_ml = ml or not (ml or dl)
    show_dl = dl or not (ml or dl)

    console.print("\n[bold]Available Detection Models[/]\n", justify="center")

    for task_name, methods in MODELS.items():
        table = Table(
            title=f"[bold cyan]{task_name}[/]",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold cyan",
            expand=True,
        )

        table.add_column("Method",      width=6,  justify="center")
        table.add_column("Description", width=40)
        table.add_column("Methodology", width=36)
        table.add_column("Output",      width=36)
        table.add_column("Status",      width=14, justify="center")

        rows_added = 0
        for method_name, info in methods.items():
            if method_name == "ml" and not show_ml:
                continue
            if method_name == "dl" and not show_dl:
                continue

            color, status_str = STATUS_STYLE[info["status"]]
            table.add_row(
                f"[bold]{method_name.upper()}[/]",
                info["description"],
                info["methodology"],
                info["output"],
                f"[{color}]{status_str}[/]",
            )
            rows_added += 1

        if rows_added:
            console.print(table)
            console.print()

def list_features():
    console.print(
        "\n[bold]Extracted Text Features[/]\n",
        justify="center",
    )

    for group_name, features in FEATURE_GROUPS.items():
        table = Table(
            title=f"[bold cyan]{group_name}[/]",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold cyan",
            expand=True,
        )

        table.add_column("Feature", width=30, style="bold")
        table.add_column("Description", ratio=1)

        for feature_name, description in features.items():
            table.add_row(feature_name, description)

        console.print(table)
        console.print()