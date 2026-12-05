"""MLflow Model Registry helpers for registering, aliasing, and verifying RAVDESS models."""

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient

from src.data.dataset import LABELS
from src.features.audio import FEATURE_NAMES
from src.models.train import DEFAULT_EXPERIMENT_NAME, configure_mlflow, resolve_tracking_uri


DEFAULT_MODEL_NAME = "ravdess-emotion-classifier"
DEFAULT_CHAMPION_ALIAS = "champion"
DEFAULT_CHALLENGER_ALIAS = "challenger"
DEFAULT_CHAMPION_REPORT = Path("reports/champion_model.json")
MODEL_RUN_KINDS = frozenset({"baseline", "tuning_trial", "single", "retrain"})


def resolve_run_model_uri(run: mlflow.entities.Run) -> str:
    """Resolve the LoggedModel URI (MLflow 3) or fallback runs:/ URI for a run."""
    outputs = getattr(run, "outputs", None)
    model_outputs = getattr(outputs, "model_outputs", None) or []
    if model_outputs:
        return f"models:/{model_outputs[0].model_id}"
    return f"runs:/{run.info.run_id}/model"


def select_best_run(
    *,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    metric_key: str = "val_macro_f1",
) -> dict[str, Any]:
    """Select the highest-scoring model run from an MLflow experiment."""
    uri, experiment_id = configure_mlflow(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )
    client = MlflowClient(tracking_uri=uri)
    runs = client.search_runs([experiment_id], max_results=1000)

    candidates = [
        run
        for run in runs
        if run.data.tags.get("run_kind", "single") in MODEL_RUN_KINDS
        and metric_key in run.data.metrics
    ]
    if not candidates:
        raise ValueError(
            f"No eligible model runs with metric {metric_key!r} found in {experiment_name!r}"
        )

    candidates.sort(key=lambda run: run.info.start_time or 0)
    best_run = max(
        candidates,
        key=lambda run: (
            run.data.metrics.get(metric_key, float("-inf")),
            run.data.metrics.get("val_accuracy", run.data.metrics.get("eval_accuracy", 0.0)),
            run.data.metrics.get("train_macro_f1", 0.0),
        ),
    )
    return _extract_run_summary(best_run)


def _extract_run_summary(run: mlflow.entities.Run) -> dict[str, Any]:
    metrics = dict(run.data.metrics)
    tags = dict(run.data.tags)
    params = dict(run.data.params)
    return {
        "run_id": run.info.run_id,
        "model_uri": resolve_run_model_uri(run),
        "config_name": tags.get("config_name", run.info.run_name or "unknown"),
        "kind": tags.get("model_family", params.get("kind", "unknown")),
        "preprocessing": params.get("preprocessing", "unknown"),
        "params": params,
        "metrics": metrics,
        "tags": tags,
        "provenance": {
            "data_table_sha256": tags.get(
                "data_table_sha256", params.get("data_table_sha256", "unknown")
            ),
            "data_dvc_md5": tags.get("data_dvc_md5", params.get("data_dvc_md5", "unknown")),
        },
        "git_commit": tags.get("git_commit", params.get("git_commit", "unknown")),
    }


def register_model_with_alias(
    *,
    model_uri: str,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str | None = DEFAULT_CHAMPION_ALIAS,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Register a logged MLflow model and attach version tags and optional alias."""
    uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = str(mv.version)

    client = MlflowClient(tracking_uri=uri)
    for key, value in (tags or {}).items():
        client.set_model_version_tag(model_name, version, key, str(value))
    if alias:
        client.set_registered_model_alias(model_name, alias, version)

    registry_uri = f"models:/{model_name}@{alias}" if alias else f"models:/{model_name}/{version}"
    return {
        "model_name": model_name,
        "version": version,
        "alias": alias,
        "registry_uri": registry_uri,
        "source_model_uri": model_uri,
    }


def set_model_alias(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_CHAMPION_ALIAS,
    version: str | int,
    tracking_uri: str | None = None,
) -> str:
    """Point a registered model alias to an existing model version."""
    uri = resolve_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=uri)
    client.set_registered_model_alias(model_name, alias, str(version))
    return f"models:/{model_name}@{alias}"


def load_registered_model(
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_CHAMPION_ALIAS,
    tracking_uri: str | None = None,
) -> Any:
    """Load a registered scikit-learn pipeline from MLflow Model Registry via alias."""
    mlflow.set_tracking_uri(resolve_tracking_uri(tracking_uri))
    return mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")


def verify_registered_model(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_CHAMPION_ALIAS,
    sample_features: np.ndarray | list[list[float]] | None = None,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Verify a registered model alias can be loaded and produces valid RAVDESS predictions."""
    uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    mv = client.get_model_version_by_alias(model_name, alias)
    registry_uri = f"models:/{model_name}@{alias}"

    model = mlflow.sklearn.load_model(registry_uri)
    features = (
        np.asarray(sample_features, dtype=float)
        if sample_features is not None
        else np.array([[150.0, 12.0, 0.75, -25.0, 4.0, -18.0]], dtype=float)
    )
    preds = [str(label) for label in model.predict(features)]
    if not preds or not set(preds) <= set(LABELS):
        raise ValueError(f"Unexpected predictions from {registry_uri}: {preds}")

    return {
        "model_name": model_name,
        "alias": alias,
        "version": str(mv.version),
        "registry_uri": registry_uri,
        "source_run_id": mv.tags.get("source_run_id", getattr(mv, "run_id", "unknown")),
        "tags": dict(mv.tags),
        "feature_names": list(FEATURE_NAMES),
        "verified_predictions": preds,
    }


def register_best_champion(
    *,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = DEFAULT_CHAMPION_ALIAS,
    run_id: str | None = None,
    report_out: Path | None = DEFAULT_CHAMPION_REPORT,
) -> dict[str, Any]:
    """Register the best validation run (or explicit run_id) as champion and verify loading."""
    uri, _ = configure_mlflow(experiment_name=experiment_name, tracking_uri=tracking_uri)
    if run_id:
        client = MlflowClient(tracking_uri=uri)
        chosen = _extract_run_summary(client.get_run(run_id))
    else:
        chosen = select_best_run(experiment_name=experiment_name, tracking_uri=uri)

    metrics = chosen["metrics"]
    val_macro_f1 = float(metrics.get("val_macro_f1", metrics.get("eval_macro_f1", 0.0)))
    val_accuracy = float(metrics.get("val_accuracy", metrics.get("eval_accuracy", 0.0)))
    train_macro_f1 = float(metrics.get("train_macro_f1", 0.0))

    version_tags = {
        "config_name": chosen["config_name"],
        "model_family": chosen["kind"],
        "preprocessing": chosen["preprocessing"],
        "source_run_id": chosen["run_id"],
        "val_macro_f1": f"{val_macro_f1:.6f}",
        "val_accuracy": f"{val_accuracy:.6f}",
        "git_commit": chosen["git_commit"],
        **chosen["provenance"],
    }
    registered = register_model_with_alias(
        model_uri=chosen["model_uri"],
        model_name=model_name,
        alias=alias,
        tags=version_tags,
        tracking_uri=uri,
    )
    verification = verify_registered_model(
        model_name=model_name,
        alias=alias,
        tracking_uri=uri,
    )

    record = {
        "model_name": registered["model_name"],
        "version": registered["version"],
        "alias": registered["alias"],
        "registry_uri": registered["registry_uri"],
        "source_run_id": chosen["run_id"],
        "source_model_uri": chosen["model_uri"],
        "config_name": chosen["config_name"],
        "kind": chosen["kind"],
        "preprocessing": chosen["preprocessing"],
        "feature_names": list(FEATURE_NAMES),
        "labels": list(LABELS),
        "val_macro_f1": val_macro_f1,
        "val_accuracy": val_accuracy,
        "train_macro_f1": train_macro_f1,
        "val_per_class_recall": {
            label: float(metrics.get(f"validation_recall_{label}", metrics.get(f"eval_recall_{label}", 0.0)))
            for label in LABELS
        },
        "provenance": chosen["provenance"],
        "git_commit": chosen["git_commit"],
        "verified_predictions": verification["verified_predictions"],
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--alias", default=DEFAULT_CHAMPION_ALIAS)
    parser.add_argument("--run-id", default=None, help="Explicit MLflow run_id to register")
    parser.add_argument("--report-out", type=Path, default=DEFAULT_CHAMPION_REPORT)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify loading models:/<model-name>@<alias> without registering a new version",
    )
    args = parser.parse_args()

    if args.verify:
        result = verify_registered_model(
            model_name=args.model_name,
            alias=args.alias,
            tracking_uri=args.tracking_uri,
        )
    else:
        result = register_best_champion(
            experiment_name=args.experiment_name,
            tracking_uri=args.tracking_uri,
            model_name=args.model_name,
            alias=args.alias,
            run_id=args.run_id,
            report_out=args.report_out,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
