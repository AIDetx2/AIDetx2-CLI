import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import box
import joblib

import json
from typing import Optional

from sklearn.model_selection import GroupShuffleSplit


from rich.console import Console

console = Console()


CLASSIFIERS = {
    "GNB": lambda: GaussianNB(),
    "SVM": lambda: LinearSVC(C=1.0, max_iter=2000),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "XGB": lambda: XGBClassifier(n_estimators=200, eval_metric="logloss", random_state=42),
    "MLP": lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
}

CLASSIFIERS_MODEL = {
    "GNB": lambda: GaussianNB(),
    "SVM": lambda: LinearSVC(C=1.0, max_iter=2000),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "XGB": lambda: XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=42),
    "MLP": lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
}


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

""" def train_model(
    task:        str,
    features:    Path,
    output_dir:  Path,
    classifiers: list[str],
    test_size:   float,
    val_size:    float,
    cross_validate: bool,
    save_all:    bool,
    prefix: str,
    train_features: Optional[Path] = None,
    val_features: Optional[Path] = None,
    test_features: Optional[Path] = None,
):
    
    if task == "binary":
        train_binary(features, output_dir, classifiers, test_size, val_size, cross_validate, save_all,prefix)
    elif task == "model":
        train_model_detection(features, output_dir, classifiers, test_size, val_size, cross_validate, save_all,prefix)
 """

def train_model(
    task: str,
    features: Optional[Path],
    output_dir: Path,
    classifiers: list[str],
    test_size: float,
    val_size: float,
    cross_validate: bool,
    save_all: bool,
    prefix: str,
    train_features: Optional[Path] = None,
    val_features: Optional[Path] = None,
    test_features: Optional[Path] = None,
):
    """Entry point: validate arguments and dispatch to the correct trainer."""
    if task not in ("binary", "model"):
        raise ValueError(f"Unsupported task: {task}")

    presplit = [train_features, val_features, test_features]
    using_presplit = all(path is not None for path in presplit)
    using_single = features is not None

    if using_single == using_presplit:
        raise ValueError(
            "Provide either --features or all three pre-split feature files."
        )

    if any(path is not None for path in presplit) and not using_presplit:
        raise ValueError(
            "Pre-split mode requires --train-features, "
            "--val-features and --test-features."
        )

    trainer = train_binary if task == "binary" else train_model_detection

    trainer(
        features=features,
        train_features=train_features,
        val_features=val_features,
        test_features=test_features,
        output_dir=output_dir,
        classifiers=classifiers,
        test_size=test_size,
        val_size=val_size,
        cross_validate=cross_validate,
        save_all=save_all,
        prefix=prefix,
    )


def _load_training_data(
    features: Optional[Path],
    train_features: Optional[Path],
    val_features: Optional[Path],
    test_features: Optional[Path],
    task: str,
    test_size: float,
    val_size: float,
):
    """Load a single CSV and split it, or load pre-split CSV files."""

    def load_csv(path: Path):
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")

        df = pd.read_csv(path)

        if "label" not in df.columns:
            raise ValueError(f"Missing 'label' column in {path}")

        # doc_id is used for grouping, never as a model feature.
        feature_columns = [
            col for col in df.columns
            if col not in {"label", "doc_id"}
        ]

        if not feature_columns:
            raise ValueError(f"No feature columns found in {path}")

        X = df[feature_columns].apply(pd.to_numeric, errors="raise")
        y = df["label"]

        return X, y, feature_columns, df

    # ---------------------------------------------------------
    # Pre-split mode
    # ---------------------------------------------------------
    if all(p is not None for p in (
        train_features, val_features, test_features
    )):
        X_train, y_train, columns, train_df = load_csv(train_features)
        X_val, y_val, val_columns, _ = load_csv(val_features)
        X_test, y_test, test_columns, _ = load_csv(test_features)

        if not (columns == val_columns == test_columns):
            raise ValueError(
                "Train, validation and test CSVs must have identical "
                "feature columns in the same order."
            )

        if set(y_val.unique()) - set(y_train.unique()):
            raise ValueError(
                "Validation data contains classes absent from training."
            )

        if set(y_test.unique()) - set(y_train.unique()):
            raise ValueError(
                "Test data contains classes absent from training."
            )

        # Ensure numeric matrices and feature order are consistent.
        X_val = X_val[columns]
        X_test = X_test[columns]

        console.print(
            f"[cyan]Loaded pre-split data:[/] "
            f"train={len(X_train):,}, val={len(X_val):,}, "
            f"test={len(X_test):,}"
        )

        _print_distribution(y_train)
        _print_distribution(y_val)
        _print_distribution(y_test)

        return (
            X_train, y_train,
            X_val, y_val,
            X_test, y_test,
            columns,
        )

    # ---------------------------------------------------------
    # Single CSV mode
    # ---------------------------------------------------------
    if features is None:
        raise ValueError(
            "Provide --features or all three pre-split CSV files."
        )

    X, y, columns, df = load_csv(features)

    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError(
            "test_size and val_size must be positive and sum to less than 1."
        )

    groups = df["doc_id"] if "doc_id" in df.columns else None

    if groups is not None:
        # Split by document so blocks from the same document cannot leak
        # across train, validation and test sets.
        if groups.isna().any():
            raise ValueError("doc_id contains missing values.")

        if groups.nunique() < 3:
            raise ValueError(
                "At least three distinct document IDs are needed "
                "for group-based train/validation/test splitting."
            )

        first_split = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size + val_size,
            random_state=42,
        )
        train_idx, temp_idx = next(
            first_split.split(X, y, groups=groups)
        )

        temp_groups = groups.iloc[temp_idx]
        val_fraction = val_size / (test_size + val_size)

        second_split = GroupShuffleSplit(
            n_splits=1,
            test_size=1 - val_fraction,
            random_state=42,
        )
        val_rel_idx, test_rel_idx = next(
            second_split.split(
                X.iloc[temp_idx],
                y.iloc[temp_idx],
                groups=temp_groups,
            )
        )

        val_idx = temp_idx[val_rel_idx]
        test_idx = temp_idx[test_rel_idx]

        # Check that all classes occur in every split.
        expected_classes = set(y.unique())
        for name, indices in (
            ("train", train_idx),
            ("validation", val_idx),
            ("test", test_idx),
        ):
            if set(y.iloc[indices].unique()) != expected_classes:
                raise ValueError(
                    f"The group-based {name} split does not contain "
                    "every class. Use more documents per class or "
                    "provide pre-split CSVs."
                )

        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    else:
        # Standard stratified split when document IDs are unavailable.
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=test_size + val_size,
            stratify=y,
            random_state=42,
        )

        val_fraction = val_size / (test_size + val_size)

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=1 - val_fraction,
            stratify=y_temp,
            random_state=42,
        )

    _print_distribution(y_train)
    _print_splits(len(df), len(X_train), len(X_val), len(X_test))

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        columns,
    )

def _encode_targets(task, y_train, y_val, y_test, output_dir):
    if task == "binary":
        label_map = {"Human": 0, "AI": 1}
        target_names = ["Human", "AI"]
    else:
        label_map = {
            "deepseek": 0,
            "gpt_oss": 1,
            "llama": 2,
            "mistral7b": 3,
            "mistral_nemo": 4,
        }
        target_names = list(label_map.keys())

    def encode(y):
        unknown = set(y.unique()) - set(label_map)
        if unknown:
            raise ValueError(f"Unknown labels found: {unknown}")

        return y.map(label_map).astype(int)

    y_train = encode(y_train)
    y_val = encode(y_val)
    y_test = encode(y_test)

    # Keep your existing label_map.json saving logic here.

    return y_train, y_val, y_test, target_names

def _train_classifiers(
    task: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: list[str],
    output_dir: Path,
    classifiers: list[str],
    cross_validate: bool,
    save_all: bool,
    prefix: str,
    target_names: list[str],
):
    output_dir.mkdir(parents=True, exist_ok=True)

    requested = (
        list(CLASSIFIERS_MODEL)
        if any(name.upper() == "ALL" for name in classifiers)
        else [name.upper() for name in classifiers]
    )

    invalid = set(requested) - set(CLASSIFIERS_MODEL)
    if invalid:
        raise ValueError(f"Unknown classifiers: {sorted(invalid)}")

    if not requested:
        raise ValueError("Select at least one classifier.")

    scoring = "f1_macro"
    best_f1 = -1.0
    best_name = None
    best_pipeline = None

    for name in requested:
        pipeline, val_f1 = _train_one(
            name=name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            target_names=target_names,
            cross_validate=cross_validate,
            scoring=scoring,
        )

        model_filename = f"{prefix + '_' if prefix else ''}model_{name}.joblib"
        model_path = output_dir / model_filename

        if save_all:
            joblib.dump(pipeline, model_path)

            with open(
                output_dir / f"{model_path.stem}_feature_order.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(feature_columns, f, indent=2)

            console.print(f"[dim]Saved:[/] {model_path}")

        # Choose using validation macro-F1, never test macro-F1.
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_name = name
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No classifier was successfully trained.")

    best_filename = (
        f"{prefix + '_' if prefix else ''}model_{best_name}.joblib"
    )
    best_path = output_dir / best_filename

    joblib.dump(best_pipeline, best_path)

    feature_order_path = output_dir / f"{best_path.stem}_feature_order.json"
    with open(feature_order_path, "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2)

    console.print(
        Panel(
            f"[bold green]{best_name}[/]\n"
            f"Validation macro-F1: [green]{best_f1:.4f}[/]\n"
            f"Saved model: [cyan]{best_path}[/]\n"
            f"Feature order: [cyan]{feature_order_path}[/]",
            title="[bold]Best Attribution Model[/]",
            expand=False,
        )
    )
# ══════════════════════════════════════════════════════════════════════════════
# BINARY
# ══════════════════════════════════════════════════════════════════════════════

def train_binary(
    features:    Path,
    output_dir:  Path,
    classifiers: list[str],
    test_size:   float,
    val_size:    float,
    cross_validate: bool,
    save_all:    bool,
    prefix: str,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    console.print(Panel(f"[cyan]Features:[/] {features}\n[cyan]Output:[/]   {output_dir}", title="[bold]Binary Training[/]", expand=False))

    df = pd.read_csv(features)
    X  = df.drop(columns=["label"])
    y  = df["label"]

    _print_distribution(y, label_map={0: "Human", 1: "AI"})

    # ── Split ─────────────────────────────────────────────────────────────────
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    _print_splits(len(df), len(X_train), len(X_val), len(X_test))

    # ── Train ─────────────────────────────────────────────────────────────────
    clf_names = list(CLASSIFIERS.keys()) if "ALL" in classifiers else classifiers
    results    = {}
    best_f1, best_name, best_pipeline = 0, None, None

    for name in clf_names:
        pipeline, val_f1 = _train_one(
            name         = name,
            X_train      = X_train, y_train = y_train,
            X_val        = X_val,   y_val   = y_val,
            X_test       = X_test,  y_test  = y_test,
            target_names = ["Human", "AI"],
            cross_validate = cross_validate,
            scoring      = "f1",
        )
        results[name] = pipeline

        if save_all:
            joblib.dump(pipeline, output_dir / f"{prefix + '_' if prefix else ''}binary_{name}.joblib")
            console.print(f"  [dim]Saved:[/] {prefix + '_' if prefix else ''}binary_{name}.joblib")

        if val_f1 > best_f1:
            best_f1, best_name, best_pipeline = val_f1, name, pipeline

    # ── Save best ─────────────────────────────────────────────────────────────
    best_filename = f"{prefix + '_' if prefix else ''}binary_{best_name}.joblib"
    best_path = output_dir / best_filename
    joblib.dump(best_pipeline, best_path)
    console.print(Panel(
        f"[bold green]{best_name}[/]  val F1: [green]{best_f1:.4f}[/]\nSaved → [cyan]{best_path}[/]",
        title="[bold]Best Model[/]", expand=False
    ))


# ══════════════════════════════════════════════════════════════════════════════
# SHARED TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def _train_one(name, X_train, y_train, X_val, y_val, X_test, y_test, target_names, cross_validate, scoring):

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     CLASSIFIERS[name]()),
    ])

    with Progress(SpinnerColumn(), TextColumn(f"[cyan]Training {name}...[/]"), transient=True) as p:
        p.add_task("")

        if cross_validate:
            cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring=scoring, n_jobs=-1)
        
        pipeline.fit(X_train, y_train)

    # ── Metrics ───────────────────────────────────────────────────────────────
    y_val_pred  = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)

    #val_f1   = f1_score(y_val,  y_val_pred,  average="macro")
    val_f1 = f1_score(
        y_val, y_val_pred,
        labels=list(range(len(target_names))),
        average="macro",
        zero_division=0,
    )

    test_f1 = f1_score(
        y_test, y_test_pred,
        labels=list(range(len(target_names))),
        average="macro",
        zero_division=0,
    )
    val_acc  = accuracy_score(y_val, y_val_pred)
    #test_f1  = f1_score(y_test, y_test_pred, average="macro")
    test_acc = accuracy_score(y_test, y_test_pred)

    # ── Print metrics table ───────────────────────────────────────────────────
    table = Table(title=f"[bold]{name}[/]", box=box.ROUNDED, header_style="bold cyan", show_lines=True)
    table.add_column("Split", width=8)
    table.add_column("F1",    width=10, justify="right")
    table.add_column("Accuracy", width=10, justify="right")

    if cross_validate:
        table.add_row("CV (train)", f"{cv.mean():.4f} ±{cv.std():.4f}", "-")
    table.add_row("Val",  f"{val_f1:.4f}",  f"{val_acc:.4f}")
    table.add_row("Test", f"{test_f1:.4f}", f"{test_acc:.4f}")
    console.print(table)

    # ── Classification report ─────────────────────────────────────────────────
    console.print(f"[dim]{classification_report(y_test, y_test_pred, target_names=target_names)}[/]")
    """ console.print(
        f"[dim]{classification_report(
            y_test,
            y_test_pred,
            labels=list(range(len(target_names))),
            target_names=target_names,
            zero_division=0,
        )}[/]"
    ) """

    # ── First 20 predictions ──────────────────────────────────────────────────
    _print_predictions(y_test, y_test_pred, target_names)

    return pipeline, val_f1


def train_model_detection(
    features: Optional[Path],
    train_features: Optional[Path],
    val_features: Optional[Path],
    test_features: Optional[Path],
    output_dir: Path,
    classifiers: list[str],
    test_size: float,
    val_size: float,
    cross_validate: bool,
    save_all: bool,
    prefix: str,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(Panel(
        f"[cyan]Task:[/] Multiclass attribution\n"
        f"[cyan]Output:[/] {output_dir}",
        title="[bold]Model Training[/]",
        expand=False,
    ))

    # 1. Load pre-split data or split the single CSV.
    X_train, y_train, X_val, y_val, X_test, y_test, feature_columns = (
        _load_training_data(
            features=features,
            train_features=train_features,
            val_features=val_features,
            test_features=test_features,
            task="model",
            test_size=test_size,
            val_size=val_size,
        )
    )

    # 2. Encode generator labels consistently.
    y_train, y_val, y_test, target_names = _encode_targets(
        task="model",
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        output_dir=output_dir,
    )

    # 3. Train, evaluate and save the attribution classifiers.
    _train_classifiers(
        task="model",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_columns=feature_columns,
        output_dir=output_dir,
        classifiers=classifiers,
        cross_validate=cross_validate,
        save_all=save_all,
        prefix=prefix,
        target_names=target_names,
    )

# ══════════════════════════════════════════════════════════════════════════════
# DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

#change this later
def _print_distribution(y, label_map=None):
    table = Table(title="Class Distribution", box=box.SIMPLE, header_style="bold cyan")
    table.add_column("Label",   width=14)
    table.add_column("Samples", width=10, justify="right")
    table.add_column("Share",   width=10, justify="right")
    total = len(y)
    for val, count in y.value_counts().items():
        label = label_map.get(val, str(val)) if label_map else str(val)
        share = count / total if total > 0 else 0.0
        table.add_row(
            label,
            f"{count:,}",
            f"{share:.1%}",
        )
        #table.add_row(label, str(500000), f"{0.5:.1%}")
    console.print(table)


def _print_splits(total, n_train, n_val, n_test):
    table = Table(title="Data Splits", box=box.SIMPLE, header_style="bold cyan")
    table.add_column("Split",   width=8)
    table.add_column("Samples", width=10, justify="right")
    table.add_column("Share",   width=10, justify="right")
    table.add_row("Train", str(n_train), f"{n_train/total:.0%}")
    table.add_row("Val",   str(n_val),   f"{n_val/total:.0%}")
    table.add_row("Test",  str(n_test),  f"{n_test/total:.0%}")
    console.print(table)


def _print_predictions(y_test, y_pred, target_names):
    y_arr = np.array(y_test)
    table = Table(title="First 20 Predictions", box=box.SIMPLE, header_style="bold cyan")
    table.add_column("#",         width=4,  justify="right", style="dim")
    table.add_column("True",      width=12, justify="right")
    table.add_column("Predicted", width=12, justify="right")
    table.add_column("",          width=4,  justify="center")

    for i in range(min(20, len(y_arr))):
        true_label = target_names[y_arr[i]]
        pred_label = target_names[y_pred[i]]
        correct    = "[green]✓[/]" if y_arr[i] == y_pred[i] else "[red]✗[/]"
        table.add_row(str(i), true_label, pred_label, correct)

    wrong = np.sum(y_arr != y_pred)
    console.print(table)
    console.print(f"  Wrong: [red]{wrong}[/]/{len(y_arr)} ([red]{wrong/len(y_arr):.2%}[/])\n")