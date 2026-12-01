import csv
import math

import numpy as np
import pytest
import soundfile as sf

from src.data.dataset import COLUMNS, LABELS, SPLITS, export, partition, validate
from src.features.audio import FEATURE_NAMES, extract_features
from src.models.core import make_classifier, metric_bundle


def test_audio_and_export(tmp_path):
    rate = 16000
    wav = tmp_path / "clip.wav"
    sf.write(wav, 0.25 * np.sin(2 * np.pi * 200 * np.arange(rate) / rate), rate)
    features = extract_features(wav)
    assert tuple(features) == FEATURE_NAMES
    assert features["pitch_median_hz"] == pytest.approx(200, abs=5)
    sf.write(wav, np.zeros(rate), rate)
    assert math.isnan(extract_features(wav)["pitch_median_hz"])
    annotations = tmp_path / "annotations.csv"
    annotations.write_text("clip_id,exchange,filepath,label\n1,1,clip.wav,neutral\n")
    table = tmp_path / "clips.csv"
    export(annotations, tmp_path, table)
    with table.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert [float(row[name]) for name in FEATURE_NAMES[:3]] == [0, 0, 0]


@pytest.mark.parametrize("error", [None, "schema", "feature", "label", "split", "duplicate"])
def test_validate(tmp_path, error):
    table = tmp_path / "clips.csv"
    rows = [
        [index, exchange, partition(exchange), label, 200, 0, 1, -25, 2, -20]
        for index, (exchange, label) in enumerate(
            ((exchange, label) for exchange in (1, 3, 13, 14) for label in LABELS), 1
        )
    ]
    columns = COLUMNS
    if error == "schema":
        columns = ("id", *COLUMNS[1:])
    elif error == "feature":
        rows[0][4] = "nan"
    elif error == "label":
        rows[0][3] = "unknown"
    elif error == "split":
        rows[0][2] = "test"
    elif error == "duplicate":
        rows.append(rows[0])
    with table.open("w", newline="") as handle:
        csv.writer(handle).writerows([columns, *rows])
    if error:
        with pytest.raises(ValueError):
            validate(table)
    else:
        assert {name: len(rows) for name, rows in validate(table).items()} == dict.fromkeys(SPLITS, 3)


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
