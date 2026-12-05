import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from mlflow import MlflowClient

from src.data.dataset import COLUMNS, LABELS, partition
from src.features.audio import FEATURE_NAMES
from src.models.registry import (
    load_registered_model,
    main as registry_main,
    register_best_champion,
    set_model_alias,
    verify_registered_model,
)
from src.models.train import default_configurations, load_split_arrays, run_experiments, train_and_log_run


def _write_synthetic_table(table_path: Path, dvc_path: Path | None = None) -> None:
    rng = np.random.default_rng(7)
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
            "outs:\n- md5: cafebabe12345678\n  size: 1234\n  hash: md5\n  path: clips.csv\n",
            encoding="utf-8",
        )


def test_register_best_champion_bundles_preprocessing_and_verifies(tmp_path):
    table_path = tmp_path / "clips.csv"
    dvc_path = tmp_path / "clips.csv.dvc"
    report_path = tmp_path / "champion_model.json"
    _write_synthetic_table(table_path, dvc_path)

    db_path = (tmp_path / "mlflow.db").resolve().as_posix()
    tracking_uri = f"sqlite:///{db_path}"

    # Run a small subset covering majority, logistic, and svm
    subset = [
        default_configurations()[0],
        default_configurations()[3],
        default_configurations()[9],
    ]
    summary = run_experiments(
        table_path=table_path,
        dvc_file=dvc_path,
        experiment_name="registry-exp",
        tracking_uri=tracking_uri,
        summary_out=None,
        configs=subset,
    )
    assert summary["n_configurations"] == 3

    record = register_best_champion(
        experiment_name="registry-exp",
        tracking_uri=tracking_uri,
        model_name="test-emotion-clf",
        alias="champion",
        report_out=report_path,
    )
    assert record["model_name"] == "test-emotion-clf"
    assert record["version"] == "1"
    assert record["alias"] == "champion"
    assert record["registry_uri"] == "models:/test-emotion-clf@champion"
    assert record["source_run_id"] == summary["best_run"]["run_id"]
    assert record["provenance"]["data_dvc_md5"] == "cafebabe12345678"
    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["registry_uri"] == "models:/test-emotion-clf@champion"

    loaded = load_registered_model("test-emotion-clf", alias="champion", tracking_uri=tracking_uri)
    # Bundled SimpleImputer inside Pipeline must handle missing feature values cleanly.
    sample_with_nan = np.array([[np.nan, 10.0, 0.75, -25.0, 4.0, -18.0]], dtype=float)
    assert sample_with_nan.shape == (1, len(FEATURE_NAMES))
    preds = loaded.predict(sample_with_nan)
    assert preds[0] in set(LABELS)


def test_challenger_alias_promotion_and_registry_cli(tmp_path, monkeypatch):
    table_path = tmp_path / "clips.csv"
    dvc_path = tmp_path / "clips.csv.dvc"
    report_path = tmp_path / "champion_cli.json"
    _write_synthetic_table(table_path, dvc_path)

    db_path = (tmp_path / "mlflow.db").resolve().as_posix()
    tracking_uri = f"sqlite:///{db_path}"

    run_experiments(
        table_path=table_path,
        dvc_file=dvc_path,
        experiment_name="promo-exp",
        tracking_uri=tracking_uri,
        summary_out=None,
        configs=[default_configurations()[3]],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.models.registry",
            "--experiment-name",
            "promo-exp",
            "--tracking-uri",
            tracking_uri,
            "--model-name",
            "promo-clf",
            "--alias",
            "champion",
            "--report-out",
            str(report_path),
        ],
    )
    registry_main()
    assert json.loads(report_path.read_text(encoding="utf-8"))["version"] == "1"

    x_train_v2, y_train_v2, x_test, y_test = load_split_arrays(
        table_path, ("train", "batch"), "test"
    )
    v2_run = train_and_log_run(
        config_name="v2-svm",
        kind="svm",
        params={"C": 1.0, "gamma": "scale", "class_weight": "balanced"},
        x_train=x_train_v2,
        y_train=y_train_v2,
        x_eval=x_test,
        y_eval=y_test,
        train_splits=("train", "batch"),
        eval_split="test",
        run_kind="retrain",
        tracking_uri=tracking_uri,
        register_model_name="promo-clf",
        alias="challenger",
    )
    assert v2_run["registry"]["version"] == "2"
    assert v2_run["registry"]["alias"] == "challenger"

    client = MlflowClient(tracking_uri=tracking_uri)
    assert str(client.get_model_version_by_alias("promo-clf", "champion").version) == "1"
    assert str(client.get_model_version_by_alias("promo-clf", "challenger").version) == "2"

    set_model_alias(
        model_name="promo-clf",
        alias="champion",
        version="2",
        tracking_uri=tracking_uri,
    )
    verified = verify_registered_model(
        model_name="promo-clf",
        alias="champion",
        tracking_uri=tracking_uri,
    )
    assert verified["version"] == "2"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.models.registry",
            "--verify",
            "--model-name",
            "promo-clf",
            "--alias",
            "champion",
            "--tracking-uri",
            tracking_uri,
        ],
    )
    registry_main()
    with pytest.raises(Exception):
        verify_registered_model(
            model_name="promo-clf",
            alias="missing",
            tracking_uri=tracking_uri,
        )
