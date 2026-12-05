"""Training and 13-configuration MLflow experiment tracking for RAVDESS splits."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import scipy
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.data.dataset import LABELS, RAW, SPLITS, arrays, validate
from src.features.audio import FEATURE_NAMES
from src.models.core import make_classifier, metric_bundle


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_EXPERIMENT_NAME = "ravdess-emotion-recognition"
DEFAULT_MODEL_NAME = "ravdess-emotion-classifier"
DEFAULT_DVC_FILE = Path("data/raw/clips.csv.dvc")
DEFAULT_LOCAL_DB = Path("mlruns/mlflow.db")
DEFAULT_SUMMARY_PATH = Path("reports/mlflow_experiments.json")


def default_configurations() -> list[dict[str, Any]]:
    """Return the 13 experiment configurations across majority, logistic, and RBF-SVM."""
    configs: list[dict[str, Any]] = [
        {
            "name": "majority-most-frequent",
            "kind": "majority",
            "params": {"strategy": "most_frequent"},
            "group": None,
        }
    ]
    for c_value in (0.1, 1.0, 10.0):
        for class_weight in ("balanced", None):
            weight_tag = "balanced" if class_weight == "balanced" else "none"
            configs.append({
                "name": f"logistic-c{c_value}-{weight_tag}",
                "kind": "logistic",
                "params": {"C": c_value, "class_weight": class_weight, "max_iter": 2000},
                "group": "logistic-tuning",
            })
    for c_value in (0.5, 1.0, 5.0):
        for gamma in ("scale", 0.1):
            configs.append({
                "name": f"svm-rbf-c{c_value}-gamma-{gamma}",
                "kind": "svm",
                "params": {
                    "C": c_value,
                    "gamma": gamma,
                    "kernel": "rbf",
                    "class_weight": "balanced",
                },
                "group": "svm-tuning",
            })
    return configs


def get_data_provenance(
    table_path: Path,
    dvc_file: Path | None = DEFAULT_DVC_FILE,
) -> dict[str, str]:
    """Read SHA-256 of the feature CSV and MD5 recorded by DVC if available."""
    table_sha256 = hashlib.sha256(table_path.read_bytes()).hexdigest()
    dvc_md5 = "unknown"
    if dvc_file is not None and dvc_file.is_file():
        match = re.search(
            r"^\s*-?\s*md5:\s*([0-9a-fA-F]+)",
            dvc_file.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        if match:
            dvc_md5 = match.group(1)
    return {"data_table_sha256": table_sha256, "data_dvc_md5": dvc_md5}


def get_git_commit() -> str:
    """Return the current short Git commit SHA, or 'unknown' if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_split_arrays(
    table_path: Path = RAW,
    train_splits: tuple[str, ...] = ("train",),
    eval_split: str = "validation",
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Validate feature CSV and return feature matrices and labels for chosen splits."""
    if not train_splits:
        raise ValueError("train_splits must contain at least one split")
    for split in (*train_splits, eval_split):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")

    splits = validate(table_path)
    train_rows = [row for split in train_splits for row in splits[split]]
    x_train, y_train = arrays(train_rows)
    x_eval, y_eval = arrays(splits[eval_split])
    return x_train, y_train, x_eval, y_eval


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resolve explicit, environment, or default local SQLite MLflow tracking URI."""
    if tracking_uri:
        return tracking_uri
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    DEFAULT_LOCAL_DB.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_LOCAL_DB.resolve().as_posix()}"


def configure_mlflow(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    artifact_location: str | None = None,
) -> tuple[str, str]:
    """Point MLflow to the resolved tracking URI and ensure the target experiment exists."""
    uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        if artifact_location is None and uri.startswith("sqlite:///"):
            db_path = Path(uri.removeprefix("sqlite:///"))
            artifact_location = (db_path.parent / "artifacts").resolve().as_uri()
        experiment_id = client.create_experiment(
            experiment_name,
            artifact_location=artifact_location,
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    return uri, experiment_id


def train_and_evaluate(
    *,
    config_name: str,
    kind: str,
    params: dict[str, Any] | None = None,
    x_train: np.ndarray,
    y_train: list[str] | np.ndarray,
    x_eval: np.ndarray,
    y_eval: list[str] | np.ndarray,
    train_splits: tuple[str, ...] = ("train",),
    eval_split: str = "validation",
    provenance: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fit preprocessing + classifier on training data only and evaluate on target split."""
    model_params = dict(params or {})
    # Preprocessing inside make_classifier fits strictly on x_train to avoid data leakage.
    model = make_classifier(kind, **model_params)
    model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    eval_pred = model.predict(x_eval)

    return {
        "config_name": config_name,
        "kind": kind,
        "params": model_params,
        "feature_names": list(FEATURE_NAMES),
        "train_splits": list(train_splits),
        "eval_split": eval_split,
        "train_rows": len(x_train),
        "eval_rows": len(x_eval),
        "provenance": provenance or {"data_table_sha256": "unknown", "data_dvc_md5": "unknown"},
        "train_metrics": metric_bundle(y_train, train_pred),
        "eval_metrics": metric_bundle(y_eval, eval_pred),
        "train_pred": train_pred,
        "model": model,
    }


def _build_pip_requirements() -> list[str]:
    return [
        f"scikit-learn=={sklearn.__version__}",
        f"numpy=={np.__version__}",
        f"scipy=={scipy.__version__}",
    ]


def _save_confusion_matrix_plot(
    matrix: list[list[int]],
    labels: tuple[str, ...],
    title: str,
    output_path: Path,
) -> None:
    arr = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels=labels)
    ax.set_yticks(ticks, labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    threshold = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > threshold else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _metric_payload(prefix: str, bundle: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {
        f"{prefix}_accuracy": bundle["accuracy"],
        f"{prefix}_macro_f1": bundle["macro_f1"],
    }
    for label, recall in bundle["per_class_recall"].items():
        metrics[f"{prefix}_recall_{label}"] = float(recall)
    return metrics


def _serialize_params(params: dict[str, Any]) -> dict[str, str]:
    return {key: "None" if value is None else str(value) for key, value in params.items()}


def _log_evaluation_artifacts(
    *,
    config_name: str,
    kind: str,
    model_params: dict[str, Any],
    train_splits: tuple[str, ...],
    eval_split: str,
    provenance_info: dict[str, str],
    commit_sha: str,
    train_metrics: dict[str, Any],
    eval_metrics: dict[str, Any],
) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        cm_json_path = tmp_root / f"confusion_matrix_{eval_split}.json"
        cm_json_path.write_text(
            json.dumps(
                {
                    "labels": list(LABELS),
                    "eval_split": eval_split,
                    "accuracy": eval_metrics["accuracy"],
                    "macro_f1": eval_metrics["macro_f1"],
                    "per_class_recall": eval_metrics["per_class_recall"],
                    "confusion_matrix": eval_metrics["confusion_matrix"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        cm_png_path = tmp_root / f"confusion_matrix_{eval_split}.png"
        _save_confusion_matrix_plot(
            eval_metrics["confusion_matrix"],
            LABELS,
            f"{config_name} ({eval_split})",
            cm_png_path,
        )
        summary_path = tmp_root / "run_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "config_name": config_name,
                    "kind": kind,
                    "params": model_params,
                    "train_splits": list(train_splits),
                    "eval_split": eval_split,
                    "provenance": provenance_info,
                    "git_commit": commit_sha,
                    "train_metrics": train_metrics,
                    "eval_metrics": eval_metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        mlflow.log_artifact(str(cm_json_path), artifact_path="evaluation")
        mlflow.log_artifact(str(cm_png_path), artifact_path="evaluation")
        mlflow.log_artifact(str(summary_path), artifact_path="evaluation")


def train_and_log_run(
    *,
    config_name: str,
    kind: str,
    params: dict[str, Any] | None = None,
    x_train: np.ndarray,
    y_train: list[str] | np.ndarray,
    x_eval: np.ndarray,
    y_eval: list[str] | np.ndarray,
    train_splits: tuple[str, ...] = ("train",),
    eval_split: str = "validation",
    provenance: dict[str, str] | None = None,
    git_commit: str | None = None,
    nested: bool = False,
    run_kind: str = "single",
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
    register_model_name: str | None = None,
    alias: str | None = None,
) -> dict[str, Any]:
    """Train and evaluate one model configuration, then log metrics, artifacts, and model."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    outcome = train_and_evaluate(
        config_name=config_name,
        kind=kind,
        params=params,
        x_train=x_train,
        y_train=y_train,
        x_eval=x_eval,
        y_eval=y_eval,
        train_splits=train_splits,
        eval_split=eval_split,
        provenance=provenance,
    )
    model_params = outcome["params"]
    provenance_info = outcome["provenance"]
    train_metrics = outcome["train_metrics"]
    eval_metrics = outcome["eval_metrics"]
    commit_sha = git_commit or get_git_commit()

    preprocessing = "none" if kind == "majority" else "SimpleImputer(median)+StandardScaler"
    logged_params = _serialize_params({
        "config_name": config_name,
        "kind": kind,
        "preprocessing": preprocessing,
        "train_splits": ",".join(train_splits),
        "eval_split": eval_split,
        "train_rows": len(x_train),
        "eval_rows": len(x_eval),
        "feature_names": ",".join(FEATURE_NAMES),
        **provenance_info,
        "git_commit": commit_sha,
        **model_params,
    })
    logged_tags = {
        "config_name": config_name,
        "model_family": kind,
        "run_kind": run_kind,
        "train_splits": ",".join(train_splits),
        "eval_split": eval_split,
        "git_commit": commit_sha,
        **provenance_info,
        **(tags or {}),
    }

    metrics = {
        **_metric_payload("train", train_metrics),
        **_metric_payload("eval", eval_metrics),
        **_metric_payload(eval_split, eval_metrics),
    }
    if eval_split == "validation":
        metrics["val_accuracy"] = eval_metrics["accuracy"]
        metrics["val_macro_f1"] = eval_metrics["macro_f1"]

    with mlflow.start_run(run_name=config_name, nested=nested) as run:
        mlflow.set_tags(logged_tags)
        mlflow.log_params(logged_params)
        mlflow.log_metrics(metrics)
        _log_evaluation_artifacts(
            config_name=config_name,
            kind=kind,
            model_params=model_params,
            train_splits=train_splits,
            eval_split=eval_split,
            provenance_info=provenance_info,
            commit_sha=commit_sha,
            train_metrics=train_metrics,
            eval_metrics=eval_metrics,
        )
        signature = infer_signature(x_train, outcome["train_pred"])
        model_info = mlflow.sklearn.log_model(
            outcome["model"],
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=signature,
            input_example=x_train[: min(2, len(x_train))],
            pip_requirements=_build_pip_requirements(),
        )

    registry_info: dict[str, Any] | None = None
    if register_model_name:
        from src.models.registry import register_model_with_alias

        version_tags = {
            "config_name": config_name,
            "model_family": kind,
            "preprocessing": preprocessing,
            "source_run_id": run.info.run_id,
            "eval_split": eval_split,
            f"{eval_split}_macro_f1": f"{eval_metrics['macro_f1']:.6f}",
            "git_commit": commit_sha,
            **provenance_info,
        }
        registry_info = register_model_with_alias(
            model_uri=model_info.model_uri,
            model_name=register_model_name,
            alias=alias,
            tags=version_tags,
            tracking_uri=tracking_uri or mlflow.get_tracking_uri(),
        )

    return {
        "config_name": config_name,
        "kind": kind,
        "params": model_params,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "registry": registry_info,
    }


def _select_best_run(results: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        results,
        key=lambda item: (
            item["eval_metrics"]["macro_f1"],
            item["eval_metrics"]["accuracy"],
            item["train_metrics"]["macro_f1"],
        ),
    )


def run_experiments(
    *,
    table_path: Path = RAW,
    dvc_file: Path | None = DEFAULT_DVC_FILE,
    train_splits: tuple[str, ...] = ("train",),
    eval_split: str = "validation",
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    registered_model_name: str | None = None,
    alias: str | None = "champion",
    summary_out: Path | None = DEFAULT_SUMMARY_PATH,
    configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all 13 experiment configurations with nested tuning groups and log to MLflow."""
    x_train, y_train, x_eval, y_eval = load_split_arrays(
        table_path=table_path,
        train_splits=train_splits,
        eval_split=eval_split,
    )
    provenance = get_data_provenance(table_path, dvc_file=dvc_file)
    git_commit = get_git_commit()
    resolved_uri, experiment_id = configure_mlflow(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )

    experiment_configs = configs or default_configurations()
    results: list[dict[str, Any]] = []

    standalone = [cfg for cfg in experiment_configs if not cfg.get("group")]
    grouped_names = list(dict.fromkeys(cfg["group"] for cfg in experiment_configs if cfg.get("group")))

    for cfg in standalone:
        results.append(
            train_and_log_run(
                config_name=cfg["name"],
                kind=cfg["kind"],
                params=cfg.get("params"),
                x_train=x_train,
                y_train=y_train,
                x_eval=x_eval,
                y_eval=y_eval,
                train_splits=train_splits,
                eval_split=eval_split,
                provenance=provenance,
                git_commit=git_commit,
                nested=False,
                run_kind="baseline",
            )
        )

    for group_name in grouped_names:
        group_configs = [cfg for cfg in experiment_configs if cfg.get("group") == group_name]
        with mlflow.start_run(run_name=group_name) as parent_run:
            mlflow.set_tags({
                "run_kind": "tuning_parent",
                "tuning_group": group_name,
                "train_splits": ",".join(train_splits),
                "eval_split": eval_split,
                "git_commit": git_commit,
                **provenance,
            })
            mlflow.log_params({
                "tuning_group": group_name,
                "n_trials": len(group_configs),
                "train_splits": ",".join(train_splits),
                "eval_split": eval_split,
                "git_commit": git_commit,
                **provenance,
            })
            group_results: list[dict[str, Any]] = []
            for cfg in group_configs:
                trial_result = train_and_log_run(
                    config_name=cfg["name"],
                    kind=cfg["kind"],
                    params=cfg.get("params"),
                    x_train=x_train,
                    y_train=y_train,
                    x_eval=x_eval,
                    y_eval=y_eval,
                    train_splits=train_splits,
                    eval_split=eval_split,
                    provenance=provenance,
                    git_commit=git_commit,
                    nested=True,
                    run_kind="tuning_trial",
                    tags={"tuning_group": group_name},
                )
                group_results.append(trial_result)
                results.append(trial_result)

            group_best = _select_best_run(group_results)
            mlflow.log_metrics({
                "best_eval_macro_f1": group_best["eval_metrics"]["macro_f1"],
                "best_eval_accuracy": group_best["eval_metrics"]["accuracy"],
            })
            mlflow.set_tag("best_config_name", group_best["config_name"])
            mlflow.set_tag("parent_run_id", parent_run.info.run_id)

    best = _select_best_run(results)
    registry_info: dict[str, Any] | None = None
    if registered_model_name:
        from src.models.registry import register_best_champion

        registry_info = register_best_champion(
            experiment_name=experiment_name,
            tracking_uri=resolved_uri,
            model_name=registered_model_name,
            alias=alias or "champion",
            run_id=best["run_id"],
            report_out=None,
        )

    summary = {
        "tracking_uri": resolved_uri,
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "train_splits": list(train_splits),
        "eval_split": eval_split,
        "provenance": provenance,
        "git_commit": git_commit,
        "n_configurations": len(results),
        "best_run": {
            "config_name": best["config_name"],
            "kind": best["kind"],
            "params": best["params"],
            "run_id": best["run_id"],
            "model_uri": best["model_uri"],
            "eval_macro_f1": best["eval_metrics"]["macro_f1"],
            "eval_accuracy": best["eval_metrics"]["accuracy"],
            "train_macro_f1": best["train_metrics"]["macro_f1"],
            "confusion_matrix": best["eval_metrics"]["confusion_matrix"],
        },
        "registry": registry_info,
        "runs": results,
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("experiments", "single"),
        default="experiments",
        help="Run all 13 experiment configurations or train a single configuration",
    )
    parser.add_argument("--table", type=Path, default=RAW)
    parser.add_argument("--dvc-file", type=Path, default=DEFAULT_DVC_FILE)
    parser.add_argument("--train-splits", nargs="+", default=["train"])
    parser.add_argument("--eval-split", default="validation", choices=SPLITS)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_PATH)

    # Options used when --mode single (for reusable retraining, e.g. Issue 12)
    parser.add_argument("--kind", choices=("majority", "logistic", "svm"), default="svm")
    parser.add_argument("--config-name", default=None)
    parser.add_argument("--c-value", type=float, default=1.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--class-weight", default="balanced")
    args = parser.parse_args()

    target_model = args.model_name if args.register else None
    target_alias = args.alias if args.register else None

    if args.mode == "experiments":
        summary = run_experiments(
            table_path=args.table,
            dvc_file=args.dvc_file,
            train_splits=tuple(args.train_splits),
            eval_split=args.eval_split,
            experiment_name=args.experiment_name,
            tracking_uri=args.tracking_uri,
            registered_model_name=target_model,
            alias=target_alias,
            summary_out=args.summary_out,
        )
        print(json.dumps(summary, indent=2))
        return

    configure_mlflow(
        experiment_name=args.experiment_name,
        tracking_uri=args.tracking_uri,
    )
    x_train, y_train, x_eval, y_eval = load_split_arrays(
        table_path=args.table,
        train_splits=tuple(args.train_splits),
        eval_split=args.eval_split,
    )
    provenance = get_data_provenance(args.table, dvc_file=args.dvc_file)
    class_weight = None if args.class_weight == "none" else args.class_weight
    if args.kind == "logistic":
        params: dict[str, Any] = {
            "C": args.c_value,
            "class_weight": class_weight,
            "max_iter": 2000,
        }
    elif args.kind == "svm":
        gamma: str | float = args.gamma if args.gamma in {"scale", "auto"} else float(args.gamma)
        params = {
            "C": args.c_value,
            "gamma": gamma,
            "kernel": "rbf",
            "class_weight": class_weight,
        }
    else:
        params = {"strategy": "most_frequent"}

    result = train_and_log_run(
        config_name=args.config_name or f"{args.kind}-single",
        kind=args.kind,
        params=params,
        x_train=x_train,
        y_train=y_train,
        x_eval=x_eval,
        y_eval=y_eval,
        train_splits=tuple(args.train_splits),
        eval_split=args.eval_split,
        provenance=provenance,
        run_kind="retrain" if len(args.train_splits) > 1 else "single",
        tracking_uri=args.tracking_uri,
        register_model_name=target_model,
        alias=target_alias,
    )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
