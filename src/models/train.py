"""Training and evaluation pipeline for RAVDESS splits (reusable for v1 and v2)."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.data.dataset import RAW, SPLITS, arrays, validate
from src.features.audio import FEATURE_NAMES
from src.models.core import make_classifier, metric_bundle


DEFAULT_DVC_FILE = Path("data/raw/clips.csv.dvc")


def baseline_configurations() -> list[dict[str, Any]]:
    """Return the three core model approaches required for initial evaluation."""
    return [
        {
            "name": "majority-most-frequent",
            "kind": "majority",
            "params": {"strategy": "most_frequent"},
        },
        {
            "name": "logistic-balanced",
            "kind": "logistic",
            "params": {"C": 1.0, "class_weight": "balanced", "max_iter": 2000},
        },
        {
            "name": "svm-rbf-balanced",
            "kind": "svm",
            "params": {"C": 1.0, "gamma": "scale", "kernel": "rbf", "class_weight": "balanced"},
        },
    ]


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
        "model": model,
    }


def _serializable_result(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != "model"}


def run_baseline_suite(
    *,
    table_path: Path = RAW,
    dvc_file: Path | None = DEFAULT_DVC_FILE,
    train_splits: tuple[str, ...] = ("train",),
    eval_split: str = "validation",
    summary_out: Path | None = None,
    configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train majority, logistic regression, and RBF-SVM and compare on validation split."""
    x_train, y_train, x_eval, y_eval = load_split_arrays(
        table_path=table_path,
        train_splits=train_splits,
        eval_split=eval_split,
    )
    provenance = get_data_provenance(table_path, dvc_file=dvc_file)
    chosen_configs = configs or baseline_configurations()

    results = [
        train_and_evaluate(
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
        )
        for cfg in chosen_configs
    ]
    best = max(
        results,
        key=lambda item: (item["eval_metrics"]["macro_f1"], item["eval_metrics"]["accuracy"]),
    )

    summary = {
        "train_splits": list(train_splits),
        "eval_split": eval_split,
        "provenance": provenance,
        "best_config": {
            "config_name": best["config_name"],
            "kind": best["kind"],
            "params": best["params"],
            "eval_macro_f1": best["eval_metrics"]["macro_f1"],
            "eval_accuracy": best["eval_metrics"]["accuracy"],
        },
        "runs": [_serializable_result(item) for item in results],
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("suite", "single"),
        default="suite",
        help="Evaluate all three base models or train a single reusable configuration",
    )
    parser.add_argument("--table", type=Path, default=RAW)
    parser.add_argument("--dvc-file", type=Path, default=DEFAULT_DVC_FILE)
    parser.add_argument("--train-splits", nargs="+", default=["train"])
    parser.add_argument("--eval-split", default="validation", choices=SPLITS)
    parser.add_argument("--summary-out", type=Path, default=None)

    # Options used with --mode single (reusable entry point for v2 retraining)
    parser.add_argument("--kind", choices=("majority", "logistic", "svm"), default="svm")
    parser.add_argument("--config-name", default=None)
    parser.add_argument("--c-value", type=float, default=1.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--class-weight", default="balanced")
    args = parser.parse_args()

    if args.mode == "suite":
        summary = run_baseline_suite(
            table_path=args.table,
            dvc_file=args.dvc_file,
            train_splits=tuple(args.train_splits),
            eval_split=args.eval_split,
            summary_out=args.summary_out,
        )
        print(json.dumps(summary, indent=2))
        return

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

    result = train_and_evaluate(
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
    )
    payload = _serializable_result(result)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
