"""Build and validate the RAVDESS manifest, mono 16 kHz WAVs, and feature table."""

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from src.features.audio import FEATURE_NAMES, SAMPLE_RATE, convert_to_mono_16khz, extract_features


EMOTION_CODES = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
LABELS = ("neutral", "sad", "angry")
ARCHIVE = Path("data/Audio_Speech_Actors_01-24.zip")
WAV_DIR = Path("data/raw/wavs")
MANIFEST = Path("data/raw/manifest.csv")
RAW = Path("data/raw/clips.csv")
SPLITS = ("train", "validation", "batch", "test")
MANIFEST_COLUMNS = ("clip_id", "actor_id", "split", "label", "filepath")
COLUMNS = ("clip_id", "actor_id", "split", "label", *FEATURE_NAMES)
BOUNDS = ((0, 460), (0, 220), (0, 1), (-120.001, 0.001), (0, 121), (-120.001, 0.001))


def partition(actor_id: int) -> str:
    """Map a RAVDESS actor ID (1-24) to its fixed actor-disjoint split."""
    if not 1 <= actor_id <= 24:
        raise ValueError(f"Unknown actor_id {actor_id}")
    if actor_id >= 21:
        return "test"
    if actor_id >= 19:
        return "batch"
    if actor_id >= 15:
        return "validation"
    return "train"


def parse_ravdess_filename(member: str) -> tuple[str, int]:
    """Parse emotion label and actor ID from a RAVDESS speech WAV path."""
    posix = PurePosixPath(member.replace("\\", "/"))
    if posix.suffix.lower() != ".wav":
        raise ValueError(f"Expected .wav file, got {member}")
    parts = posix.stem.split("-")
    if len(parts) != 7 or any(len(part) != 2 or not part.isdigit() for part in parts):
        raise ValueError(f"Invalid RAVDESS filename format: {member}")
    modality, channel, emotion_code, *_middle, actor_code = parts
    if modality != "03" or channel != "01":
        raise ValueError(f"Expected audio-only speech clip (03-01-*), got {member}")
    if emotion_code not in EMOTION_CODES:
        raise ValueError(f"Unknown RAVDESS emotion code {emotion_code} in {member}")
    actor_id = int(actor_code)
    if not 1 <= actor_id <= 24:
        raise ValueError(f"Actor ID out of range in {member}")
    if len(posix.parts) > 1 and posix.parent.name.startswith("Actor_"):
        if posix.parent.name != f"Actor_{actor_id:02d}":
            raise ValueError(f"Directory actor mismatch in {member}")
    return EMOTION_CODES[emotion_code], actor_id


def validate_features(values: list[float]) -> None:
    """Validate feature count, finiteness, bounds, and pitch-voicing consistency."""
    if len(values) != len(BOUNDS):
        raise ValueError("Expected six pitch and energy features")
    for name, value, (low, high) in zip(FEATURE_NAMES, values, BOUNDS):
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {name}: expected a finite value from {low} to {high}")
    if (values[2] == 0 and any(values[:2])) or (values[2] > 0 and values[0] < 59):
        raise ValueError("Pitch must be consistent with the voiced fraction")


def _validate_splits_and_actors(result: dict[str, list[dict]], labels: tuple[str, ...]) -> None:
    """Verify every split has all target classes and actors never leak across splits."""
    actor_to_split: dict[int, str] = {}
    for split, rows in result.items():
        if {row["label"] for row in rows} != set(labels):
            raise ValueError(f"{split} must contain all three classes")
        for row in rows:
            actor_id = row["actor_id"]
            previous = actor_to_split.get(actor_id)
            if previous is not None and previous != split:
                raise ValueError(f"Actor {actor_id} leaks across splits {previous} and {split}")
            actor_to_split[actor_id] = split


def _read_and_check_identity(raw: dict, line_num: int, seen_ids: set[int]) -> tuple[int, int, str]:
    """Validate non-empty fields, unique clip_id, actor_id, split, and label."""
    if None in raw or any(value is None or value == "" for value in raw.values()):
        raise ValueError(f"Missing or extra field in line {line_num}")
    clip_id = int(raw["clip_id"])
    actor_id = int(raw["actor_id"])
    split = partition(actor_id)
    if clip_id <= 0 or clip_id in seen_ids or raw["split"] != split or raw["label"] not in LABELS:
        raise ValueError(f"Invalid identity, split or label on line {line_num}")
    seen_ids.add(clip_id)
    return clip_id, actor_id, split


def validate_manifest(source: Path, wav_dir: Path | None = None) -> dict[str, list[dict]]:
    """Validate manifest schema, labels, actor splits, and optional mono 16 kHz WAVs."""
    result = {split: [] for split in SPLITS}
    seen_ids: set[int] = set()
    seen_paths: set[str] = set()
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError("Unexpected manifest CSV schema")
        for raw in reader:
            clip_id, actor_id, split = _read_and_check_identity(raw, reader.line_num, seen_ids)
            relpath = PurePosixPath(raw["filepath"])
            if relpath.is_absolute() or ".." in relpath.parts or raw["filepath"] in seen_paths:
                raise ValueError(f"Invalid or duplicate filepath on line {reader.line_num}")
            seen_paths.add(raw["filepath"])
            if wav_dir is not None:
                wav_path = wav_dir / raw["filepath"]
                if not wav_path.is_file():
                    raise ValueError(f"Missing converted WAV: {wav_path}")
                info = sf.info(wav_path)
                if info.samplerate != SAMPLE_RATE or info.channels != 1:
                    raise ValueError(f"Expected 16 kHz mono WAV at {wav_path}")
            result[split].append({
                "clip_id": clip_id,
                "actor_id": actor_id,
                "label": raw["label"],
                "filepath": raw["filepath"],
            })
    _validate_splits_and_actors(result, LABELS)
    return result


def validate(source: Path) -> dict[str, list[dict]]:
    """Validate the extracted feature CSV schema, bounds, labels, and actor splits."""
    result = {split: [] for split in SPLITS}
    seen_ids: set[int] = set()
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Unexpected feature CSV schema")
        for raw in reader:
            clip_id, actor_id, split = _read_and_check_identity(raw, reader.line_num, seen_ids)
            values = [float(raw[name]) for name in FEATURE_NAMES]
            validate_features(values)
            result[split].append({
                "clip_id": clip_id,
                "actor_id": actor_id,
                "label": raw["label"],
                "features": values,
            })
    _validate_splits_and_actors(result, LABELS)
    return result


def _collect_archive_members(
    archive: zipfile.ZipFile, labels: tuple[str, ...],
) -> list[tuple[str, int, str, str]]:
    """Collect sorted (relpath, actor_id, label, zip_member) tuples for selected classes."""
    selected: list[tuple[str, int, str, str]] = []
    seen_relpaths: set[str] = set()
    for info in archive.infolist():
        if info.is_dir():
            continue
        posix = PurePosixPath(info.filename.replace("\\", "/"))
        if "__MACOSX" in posix.parts or posix.suffix.lower() != ".wav":
            continue
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"Unsafe archive entry path: {info.filename}")
        label, actor_id = parse_ravdess_filename(info.filename)
        if label not in labels:
            continue
        relpath = f"Actor_{actor_id:02d}/{posix.name}"
        if relpath in seen_relpaths:
            raise ValueError(f"Duplicate clip in archive: {relpath}")
        seen_relpaths.add(relpath)
        selected.append((relpath, actor_id, label, info.filename))
    selected.sort(key=lambda item: (item[1], item[0]))
    if not selected:
        raise ValueError("No matching RAVDESS WAV clips found in archive")
    return selected


def export(
    archive_path: Path,
    manifest_path: Path,
    table_path: Path,
    wav_dir: Path,
    labels: tuple[str, ...] = LABELS,
) -> dict[str, str]:
    """Extract selected classes from ZIP, convert to mono 16 kHz, and export CSVs."""
    manifest_rows = []
    feature_rows = []
    with zipfile.ZipFile(archive_path, "r") as archive, tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        members = _collect_archive_members(archive, labels)
        for clip_id, (relpath, actor_id, label, member) in enumerate(members, 1):
            staged = tmp_root / f"{clip_id:04d}.wav"
            staged.write_bytes(archive.read(member))
            converted = wav_dir / relpath
            convert_to_mono_16khz(staged, converted)
            features = extract_features(converted)
            if features["voiced_fraction"] == 0:
                features["pitch_median_hz"] = features["pitch_std_hz"] = 0.0
            split = partition(actor_id)
            manifest_rows.append({
                "clip_id": clip_id,
                "actor_id": actor_id,
                "split": split,
                "label": label,
                "filepath": relpath,
            })
            feature_rows.append({
                "clip_id": clip_id,
                "actor_id": actor_id,
                "split": split,
                "label": label,
                **{name: f"{value:.8f}" for name, value in features.items()},
            })

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(feature_rows)

    validate_manifest(manifest_path, wav_dir=wav_dir)
    validate(table_path)
    return {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "table_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
    }


def arrays(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Convert validated rows into a feature matrix and label list."""
    return np.array([row["features"] for row in rows]), [row["label"] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Official RAVDESS speech ZIP archive")
    parser.add_argument("--wav-dir", type=Path, default=WAV_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--table", type=Path, default=RAW)
    args = parser.parse_args()
    if args.archive:
        export(args.archive, args.manifest, args.table, args.wav_dir)
    if args.manifest.is_file():
        wav_dir = args.wav_dir if args.wav_dir.is_dir() else None
        validate_manifest(args.manifest, wav_dir=wav_dir)
    splits = validate(args.table)
    summary = {
        "table_sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
        "counts": {split: len(rows) for split, rows in splits.items()},
    }
    if args.manifest.is_file():
        summary["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
