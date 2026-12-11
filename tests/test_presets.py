"""Checks of the city climate presets shipped with the program."""
import os
import tempfile

from iri_predictor.batch import load_climate_presets, write_preset_template
from iri_predictor.config import PRESET_DATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_shipped_presets_load():
    p = load_climate_presets(os.path.join(ROOT, "iraq_climate_presets.csv"))
    assert len(p) == len(PRESET_DATA) == 11
    for city, mat, t_hot, precip, hum, _cls in PRESET_DATA:
        assert p[city] == {"mat": mat, "t_hot": t_hot, "precip": precip, "hum": hum}
        assert 15 < mat < t_hot < 45 and 50 < precip < 400 and 20 < hum < 80


def test_template_matches_shipped_values():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "presets.csv")
        assert write_preset_template(path)
        assert load_climate_presets(path) == load_climate_presets(os.path.join(ROOT, "iraq_climate_presets.csv"))
