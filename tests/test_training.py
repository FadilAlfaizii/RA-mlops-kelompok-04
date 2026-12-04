import csv
import json
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from mlflow import MlflowClient

from src.data.dataset import COLUMNS, LABELS, partition
from src.features.audio import FEATURE_NAMES
from src.models.core import make_classifier, metric_bundle
from src.models.train import (
    default_configurations,
    load_split_arrays,
    main as train_main,
    run_experiments,
    train_and_evaluate,
)


def _write_synthetic_table(table_path: Path, dvc_path: Path | None = None) -> None:
    rng = np.random.default_rng(42)
    class_centers = {
        "neutral": np.array([130.0, 10.0, 0.70, -32.0, 4.0, -24.0]),
        "sad": np.array([105.0, 7.0, 0.55, -38.0, 3.0, -30.0]),
        "angry": np.array([220.0, 35.0, 0.85, -18.0, 7.0, -10.0]),
    }
    rows = []
    clip_id = 1
    for actor_id in (1, 2, 15, 16, 19, 20, 21, 22):
        split = partition(actor_id)
        for label in LABELS:
            for _ in range(2):
                jitter = rng.normal(0.0, [5.0, 1.5, 0.05, 1.5, 0.5, 1.5])
                vals = class_centers[label] + jitter
                vals[0] = float(np.clip(vals[0], 65.0, 400.0))
                vals[1] = float(np.clip(vals[1], 1.0, 150.0))
                vals[2] = float(np.clip(vals[2], 0.1, 0.99))
                vals[3] = float(np.clip(vals[3], -90.0, -1.0))
                vals[4] = float(np.clip(vals[4], 0.5, 50.0))
                vals[5] = float(np.clip(vals[5], -90.0, -0.5))
                rows.append([
                    clip_id,
                    actor_id,
                    split,
                    label,
                    *(f"{v:.6f}" for v in vals),
                ])
                clip_id += 1

    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)

    if dvc_path is not None:
        dvc_path.write_text(
            "outs:\n- md5: deadbeef12345678\n  size: 1234\n  hash: md5\n  path: clips.csv\n",
            encoding="utf-8",
        )


def test_configurations_split_loading_and_no_leakage(tmp_path):
    configs = default_configurations()
    assert len(configs) == 13
    assert {cfg["kind"] for cfg in configs} == {"majority", "logistic", "svm"}
    assert sum(1 for cfg in configs if cfg["group"] == "logistic-tuning") == 6
    assert sum(1 for cfg in configs if cfg["group"] == "svm-tuning") == 6

    table_path = tmp_path / "clips.csv"
    _write_synthetic_table(table_path)
    x_train, y_train, x_val, y_val = load_split_arrays(table_path, ("train",), "validation")
    assert x_train.shape == (12, len(FEATURE_NAMES))
    assert x_val.shape == (12, len(FEATURE_NAMES))
    assert set(y_train) == set(LABELS)
    assert set(y_val) == set(LABELS)

    x_combined, y_combined, x_test, _ = load_split_arrays(table_path, ("train", "batch"), "test")
    assert x_combined.shape == (24, len(FEATURE_NAMES))
    assert len(y_combined) == 24
    assert x_test.shape == (12, len(FEATURE_NAMES))

    # Preprocessing must fit only on training split, unaffected by extreme validation outliers.
    extreme_val = np.full_like(x_val, 10_000.0)
    result = train_and_evaluate(
        config_name="logistic-leakage-check",
        kind="logistic",
        params={"C": 1.0, "class_weight": "balanced"},
        x_train=x_train,
        y_train=y_train,
        x_eval=extreme_val,
        y_eval=y_val,
    )
    scaler = result["model"].named_steps["standardscaler"]
    assert np.allclose(scaler.mean_, x_train.mean(axis=0))
    metrics = metric_bundle(y_val, make_classifier("logistic").fit(x_train, y_train).predict(x_val))
    assert set(metrics) == {"accuracy", "macro_f1", "per_class_recall", "confusion_matrix"}

    with pytest.raises(ValueError):
        load_split_arrays(table_path, (), "validation")
    with pytest.raises(ValueError):
        load_split_arrays(table_path, ("unknown",), "validation")


def test_run_experiments_logs_13_configs_and_nested_runs(tmp_path):
    table_path = tmp_path / "clips.csv"
    dvc_path = tmp_path / "clips.csv.dvc"
    summary_path = tmp_path / "mlflow_experiments.json"
    _write_synthetic_table(table_path, dvc_path)

    db_path = (tmp_path / "mlflow.db").resolve().as_posix()
    tracking_uri = f"sqlite:///{db_path}"

    summary = run_experiments(
        table_path=table_path,
        dvc_file=dvc_path,
        experiment_name="test-ravdess-exp",
        tracking_uri=tracking_uri,
        summary_out=summary_path,
    )

    assert summary["n_configurations"] == 13
    assert summary_path.is_file()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["provenance"]["data_dvc_md5"] == "deadbeef12345678"
    assert saved["best_run"]["run_id"]
    assert saved["best_run"]["model_uri"].startswith("models:/")

    client = MlflowClient(tracking_uri=tracking_uri)
    runs = client.search_runs([summary["experiment_id"]])
    assert len(runs) == 15  # 1 baseline + 2 tuning parents + 12 nested child runs
    nested_runs = [r for r in runs if "mlflow.parentRunId" in r.data.tags]
    assert len(nested_runs) == 12

    parent_runs = [r for r in runs if r.data.tags.get("run_kind") == "tuning_parent"]
    assert len(parent_runs) == 2
    for parent in parent_runs:
        assert "best_eval_macro_f1" in parent.data.metrics
        assert "best_config_name" in parent.data.tags

    config_runs = [r for r in runs if r.data.tags.get("run_kind") in {"baseline", "tuning_trial"}]
    assert len(config_runs) == 13
    for run in config_runs:
        assert "val_macro_f1" in run.data.metrics
        assert "train_macro_f1" in run.data.metrics
        assert run.data.tags["data_dvc_md5"] == "deadbeef12345678"
        assert run.data.tags["data_table_sha256"] == saved["provenance"]["data_table_sha256"]
        assert "git_commit" in run.data.tags
        eval_artifacts = [item.path for item in client.list_artifacts(run.info.run_id, "evaluation")]
        assert "evaluation/confusion_matrix_validation.json" in eval_artifacts
        assert "evaluation/confusion_matrix_validation.png" in eval_artifacts

    mlflow.set_tracking_uri(tracking_uri)
    best_model = mlflow.sklearn.load_model(saved["best_run"]["model_uri"])
    _, _, x_val, _ = load_split_arrays(table_path, ("train",), "validation")
    preds = best_model.predict(x_val)
    assert len(preds) == len(x_val)
    assert set(preds) <= set(LABELS)


def test_cli_single_mode_reusable_mlflow_run(tmp_path, monkeypatch):
    table_path = tmp_path / "clips.csv"
    dvc_path = tmp_path / "clips.csv.dvc"
    single_out = tmp_path / "single_run.json"
    _write_synthetic_table(table_path, dvc_path)

    db_path = (tmp_path / "mlflow.db").resolve().as_posix()
    tracking_uri = f"sqlite:///{db_path}"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.models.train",
            "--mode",
            "single",
            "--table",
            str(table_path),
            "--dvc-file",
            str(dvc_path),
            "--train-splits",
            "train",
            "batch",
            "--eval-split",
            "test",
            "--experiment-name",
            "retrain-exp",
            "--tracking-uri",
            tracking_uri,
            "--kind",
            "svm",
            "--c-value",
            "1.0",
            "--gamma",
            "scale",
            "--summary-out",
            str(single_out),
        ],
    )
    train_main()
    payload = json.loads(single_out.read_text(encoding="utf-8"))
    assert payload["run_id"]
    assert payload["model_uri"].startswith("models:/")
    assert 0 <= payload["eval_metrics"]["macro_f1"] <= 1
