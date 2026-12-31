from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from src.occupancy_detection import (
    FEATURES,
    REQUIRED_COLUMNS,
    TARGET,
    load_dataset,
    resolve_safe_output_dir,
    validate_sensor_records,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _valid_sample_records() -> list[dict[str, float | int]]:
    return [
        {
            "Temperature": 20.5,
            "Humidity": 27.2,
            "Light": 0.0,
            "CO2": 430.0,
            "HumidityRatio": 0.0040,
            "Occupancy": 0,
        },
        {
            "Temperature": 22.1,
            "Humidity": 31.4,
            "Light": 465.0,
            "CO2": 980.0,
            "HumidityRatio": 0.0052,
            "Occupancy": 1,
        },
    ]


def test_validate_sensor_records_accepts_valid_readings():
    assert len(FEATURES) == 5
    assert TARGET in REQUIRED_COLUMNS
    validate_sensor_records(_valid_sample_records())


def test_validate_sensor_records_rejects_empty_and_missing_columns():
    with pytest.raises(ValueError, match="vacío"):
        validate_sensor_records([])

    bad = [{"Temperature": 21.0}]
    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_sensor_records(bad)


def test_validate_sensor_records_rejects_nan_negative_and_invalid_labels():
    records_nan = _valid_sample_records()
    records_nan[0]["CO2"] = math.nan
    with pytest.raises(ValueError, match="no finito"):
        validate_sensor_records(records_nan)

    records_neg = _valid_sample_records()
    records_neg[0]["Light"] = -5.0
    with pytest.raises(ValueError, match="negativo"):
        validate_sensor_records(records_neg)

    records_label = _valid_sample_records()
    records_label[1]["Occupancy"] = 2
    with pytest.raises(ValueError, match="inválida"):
        validate_sensor_records(records_label)


def test_security_resolve_safe_output_dir_blocks_null_byte_and_empty(tmp_path):
    with pytest.raises(ValueError, match="inválida"):
        resolve_safe_output_dir("reports/\x00evil")
    with pytest.raises(ValueError, match="inválida"):
        resolve_safe_output_dir("   ")

    created = resolve_safe_output_dir(tmp_path / "figs")
    assert created.is_dir()


def test_load_dataset_rejects_invalid_id():
    try:
        import pandas  # noqa: F401
        import ucimlrepo  # noqa: F401
    except ImportError:
        pytest.skip("pandas/ucimlrepo no instalados en este entorno")
    with pytest.raises(ValueError, match="positivo"):
        load_dataset(0)


def test_notebook_has_valid_utf8_and_no_corrupted_question_marks():
    nb_path = PROJECT_ROOT / "notebooks" / "smart-office-occupancy.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        assert "Correlaci?n" not in text
        assert "An?lisis" not in text
        assert "CO?" not in text
