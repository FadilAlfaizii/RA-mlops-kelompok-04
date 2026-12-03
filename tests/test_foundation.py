import csv
import hashlib
import math
import zipfile

import numpy as np
import pytest
import soundfile as sf

from src.data.dataset import (
    COLUMNS,
    LABELS,
    MANIFEST_COLUMNS,
    SPLITS,
    export,
    parse_ravdess_filename,
    partition,
    validate,
    validate_manifest,
)
from src.features.audio import FEATURE_NAMES, SAMPLE_RATE, extract_features
from src.models.core import make_classifier, metric_bundle


def _write_ravdess_zip(zip_path, *, include_unselected=True, stereo=True):
    rate = 48_000
    t = np.arange(rate) / rate
    tone = 0.25 * np.sin(2 * np.pi * 200 * t)
    audio = np.column_stack([tone, tone]) if stereo else tone
    silence = np.zeros((rate, 2)) if stereo else np.zeros(rate)
    entries = [
        (1, "01", silence),
        (1, "04", audio),
        (1, "05", audio),
        (15, "01", audio),
        (15, "04", audio),
        (15, "05", audio),
        (19, "01", audio),
        (19, "04", audio),
        (19, "05", audio),
        (21, "01", audio),
        (21, "04", audio),
        (21, "05", audio),
    ]
    if include_unselected:
        entries.append((1, "02", audio))
        entries.append((21, "03", audio))

    with zipfile.ZipFile(zip_path, "w") as archive:
        for idx, (actor_id, emotion_code, samples) in enumerate(entries, 1):
            wav_tmp = zip_path.parent / f"_src_{idx}.wav"
            sf.write(wav_tmp, samples, rate, subtype="PCM_16")
            member = f"Actor_{actor_id:02d}/03-01-{emotion_code}-01-01-01-{actor_id:02d}.wav"
            archive.write(wav_tmp, arcname=member)
            wav_tmp.unlink()


def test_parse_ravdess_filename():
    assert parse_ravdess_filename("Actor_01/03-01-01-01-01-01-01.wav") == ("neutral", 1)
    assert parse_ravdess_filename("Actor_24/03-01-05-02-02-02-24.wav") == ("angry", 24)
    for bad in [
        "Actor_01/03-01-01-01-01-01-01.mp3",
        "Actor_01/01-01-01-01-01-01-01.wav",
        "Actor_01/03-02-01-01-01-01-01.wav",
        "Actor_01/03-01-99-01-01-01-01.wav",
        "Actor_02/03-01-01-01-01-01-01.wav",
        "Actor_25/03-01-01-01-01-01-25.wav",
    ]:
        with pytest.raises(ValueError):
            parse_ravdess_filename(bad)


def test_ravdess_zip_export_and_determinism(tmp_path):
    archive_path = tmp_path / "Audio_Speech_Actors_01-24.zip"
    _write_ravdess_zip(archive_path)

    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    hashes1 = export(archive_path, run1 / "manifest.csv", run1 / "clips.csv", run1 / "wavs")
    hashes2 = export(archive_path, run2 / "manifest.csv", run2 / "clips.csv", run2 / "wavs")

    assert hashes1 == hashes2
    assert (
        hashlib.sha256((run1 / "manifest.csv").read_bytes()).hexdigest()
        == hashes2["manifest_sha256"]
    )
    assert (
        hashlib.sha256((run1 / "clips.csv").read_bytes()).hexdigest()
        == hashes2["table_sha256"]
    )

    with (run1 / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    assert len(manifest_rows) == 12
    assert {row["label"] for row in manifest_rows} == set(LABELS)

    for row in manifest_rows:
        wav_path = run1 / "wavs" / row["filepath"]
        info = sf.info(wav_path)
        assert info.samplerate == SAMPLE_RATE
        assert info.channels == 1
        assert wav_path.read_bytes() == (run2 / "wavs" / row["filepath"]).read_bytes()

    with (run1 / "clips.csv").open(newline="", encoding="utf-8") as handle:
        clip_rows = list(csv.DictReader(handle))
    assert [float(clip_rows[0][name]) for name in FEATURE_NAMES[:3]] == [0, 0, 0]
    assert math.isfinite(float(clip_rows[1]["pitch_median_hz"]))
    assert float(clip_rows[1]["pitch_median_hz"]) == pytest.approx(200, abs=5)
    assert extract_features(run1 / "wavs" / manifest_rows[1]["filepath"])["pitch_median_hz"] == (
        pytest.approx(200, abs=5)
    )


@pytest.mark.parametrize(
    "error", [None, "schema", "feature", "label", "split", "actor", "duplicate", "missing_class"]
)
def test_validate(tmp_path, error):
    table = tmp_path / "clips.csv"
    rows = [
        [index, actor_id, partition(actor_id), label, 200, 0, 1, -25, 2, -20]
        for index, (actor_id, label) in enumerate(
            ((actor_id, label) for actor_id in (1, 15, 19, 21) for label in LABELS), 1
        )
    ]
    columns = COLUMNS
    if error == "schema":
        columns = ("id", *COLUMNS[1:])
    elif error == "feature":
        rows[0][4] = "nan"
    elif error == "label":
        rows[0][3] = "calm"
    elif error == "split":
        rows[0][2] = "test"
    elif error == "actor":
        rows[0][1] = 25
    elif error == "duplicate":
        rows.append(rows[0])
    elif error == "missing_class":
        rows[0][3] = "angry"

    with table.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([columns, *rows])
    if error:
        with pytest.raises(ValueError):
            validate(table)
    else:
        assert {name: len(split_rows) for name, split_rows in validate(table).items()} == (
            dict.fromkeys(SPLITS, 3)
        )


@pytest.mark.parametrize("error", [None, "schema", "label", "split", "missing_wav", "sample_rate"])
def test_validate_manifest(tmp_path, error):
    wav_dir = tmp_path / "wavs"
    manifest = tmp_path / "manifest.csv"
    rows = []
    for index, (actor_id, label) in enumerate(
        ((actor_id, label) for actor_id in (1, 15, 19, 21) for label in LABELS), 1
    ):
        relpath = f"Actor_{actor_id:02d}/03-01-01-01-01-01-{actor_id:02d}_{index}.wav"
        wav_path = wav_dir / relpath
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        rate = 48_000 if (error == "sample_rate" and index == 1) else SAMPLE_RATE
        sf.write(wav_path, np.zeros(rate), rate, subtype="PCM_16")
        rows.append([index, actor_id, partition(actor_id), label, relpath])

    columns = MANIFEST_COLUMNS
    if error == "schema":
        columns = (*MANIFEST_COLUMNS[:-1], "path")
    elif error == "label":
        rows[0][3] = "happy"
    elif error == "split":
        rows[0][2] = "validation"
    elif error == "missing_wav":
        (wav_dir / rows[0][4]).unlink()

    with manifest.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([columns, *rows])
    if error:
        with pytest.raises(ValueError):
            validate_manifest(manifest, wav_dir=wav_dir)
    else:
        assert {name: len(split_rows) for name, split_rows in validate_manifest(manifest, wav_dir).items()} == (
            dict.fromkeys(SPLITS, 3)
        )


@pytest.mark.parametrize("kind", ["majority", "logistic", "svm"])
def test_model(kind):
    x = np.arange(54).reshape(9, len(FEATURE_NAMES))
    y = np.repeat(LABELS, 3)
    model = make_classifier(kind).fit(x, y)
    assert model.n_features_in_ == len(FEATURE_NAMES)
    predictions = model.predict(x)
    assert set(predictions) <= set(LABELS)
    metrics = metric_bundle(y, predictions)
    assert tuple(metrics["per_class_recall"]) == LABELS
    assert np.asarray(metrics["confusion_matrix"]).shape == (3, 3)
    assert 0 <= metrics["macro_f1"] <= 1
