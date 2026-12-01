"""Build and validate the PSD feature table and its fixed dialogue splits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.features.audio import FEATURE_NAMES


LABELS = ("neutral", "tense", "escalated")
RAW = Path("data/raw/clips.csv")
SPLITS = ("train", "validation", "batch", "test")
COLUMNS = ("clip_id", "exchange", "split", "label", *FEATURE_NAMES)
BOUNDS = ((0, 460), (0, 220), (0, 1), (-120.001, 0.001), (0, 121), (-120.001, 0.001))


def partition(exchange):
    if not 1 <= exchange <= 16:
        raise ValueError(f"Unknown dialogue exchange {exchange}")
    if exchange >= 14:
        return "test"
    if exchange == 13:
        return "batch"
    if exchange in {3, 4, 6, 8, 11, 12}:
        return "validation"
    return "train"


def validate_features(values):
    if len(values) != len(BOUNDS):
        raise ValueError("Expected six pitch and energy features")
    for name, value, (low, high) in zip(FEATURE_NAMES, values, BOUNDS):
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {name}: expected a finite value from {low} to {high}")
    if (values[2] == 0 and any(values[:2])) or (values[2] > 0 and values[0] < 59):
        raise ValueError("Pitch must be consistent with the voiced fraction")


def validate(source):
    result = {split: [] for split in SPLITS}
    seen = set()
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Unexpected feature CSV schema")
        for raw in reader:
            if None in raw or any(value is None or value == "" for value in raw.values()):
                raise ValueError(f"Missing or extra field in line {reader.line_num}")
            clip = int(raw["clip_id"])
            exchange = int(raw["exchange"])
            split = partition(exchange)
            if clip <= 0 or clip in seen or raw["split"] != split or raw["label"] not in LABELS:
                raise ValueError(f"Invalid identity, split or label on line {reader.line_num}")
            seen.add(clip)
            values = [float(raw[name]) for name in FEATURE_NAMES]
            validate_features(values)
            result[split].append({
                "clip_id": clip, "exchange": exchange, "label": raw["label"], "features": values,
            })
    for split, rows in result.items():
        if {row["label"] for row in rows} != set(LABELS):
            raise ValueError(f"{split} must contain all three classes")
    return result


def export(annotations, source_root, output):
    from src.features.audio import extract_features

    rows = []
    with annotations.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            exchange = int(row["exchange"])
            features = extract_features(source_root / row["filepath"])
            if features["voiced_fraction"] == 0:
                features["pitch_median_hz"] = features["pitch_std_hz"] = 0.0
            rows.append({
                "clip_id": row["clip_id"], "exchange": exchange,
                "split": partition(exchange), "label": row["label"],
                **{name: f"{value:.8f}" for name, value in features.items()},
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def arrays(rows):
    return np.array([row["features"] for row in rows]), [row["label"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--source-root", type=Path, help="PSD root containing processed WAVs")
    parser.add_argument("--table", type=Path, default=RAW)
    args = parser.parse_args()
    if bool(args.annotations) != bool(args.source_root):
        parser.error("--annotations and --source-root must be supplied together")
    if args.annotations:
        export(args.annotations, args.source_root, args.table)
    splits = validate(args.table)
    print(json.dumps({
        "sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
        "counts": {split: len(rows) for split, rows in splits.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
