import math
from iri_predictor import core, model


def test_classify_iri_fhwa_scale():
    assert core.classify_iri(1.0)[0] == "Good"
    assert core.classify_iri(2.0)[0] == "Fair"
    assert core.classify_iri(3.0)[0] == "Poor"


def test_classify_iri_missing_value():
    assert core.classify_iri(float("nan"))[0] == ""
    assert core.classify_iri(None)[0] == ""


def test_to_float_accepts_arabic_digits_and_comma():
    assert core.to_float("\u0663\u066b\u0665") == 3.5
    assert core.to_float("3,5") == 3.5
    assert core.to_float("  ") is None


def _raw(**kw):
    raw = dict(age="5", iri="1.2", iri0="1.0", kesal="170", mat="27", t_hot="40", precip="159",
               ac="175", base="198", sub="152", hum="", esal="", horizon="5", history="")
    raw.update(kw)
    return raw


def test_parse_inputs_valid_derives_cumulative_traffic():
    cur, hist, horizon, errors = core.parse_inputs(_raw(), 10.0, 5)
    assert errors == []
    assert horizon == 5.0
    assert math.isclose(cur["esal"], 170 * 5 / 1000.0)


def test_parse_inputs_rejects_horizon_out_of_range():
    _, _, horizon, errors = core.parse_inputs(_raw(horizon="20"), 10.0, 5)
    assert horizon is None and errors


def test_parse_inputs_reports_missing_required_field():
    _, _, _, errors = core.parse_inputs(_raw(age=""), 10.0, 5)
    assert any("required" in e for e in errors)


def test_range_warnings_flags_value_outside_training_range():
    out = core.range_warnings({"age": 40.0}, {"age": (0.0, 6.0, 31.7)})
    assert len(out) == 1


def test_clip_climate_replaces_value_outside_range_by_nearest_edge():
    rng = {"t_hot": (13.9, 24.5, 35.5), "precip": (69.4, 817.8, 1821.9)}
    new, notes = core.clip_climate({"t_hot": 40.0, "precip": 50.0}, rng)
    assert new["t_hot"] == 35.5 and new["precip"] == 69.4 and len(notes) == 2
    new, notes = core.clip_climate({"t_hot": 30.0}, rng)
    assert new["t_hot"] == 30.0 and not notes


def test_standard_scaler_json_matches_manual_standardisation():
    import numpy as np
    sc = model.StandardScalerJSON({"mean": [1.0, 2.0], "scale": [2.0, 4.0]})
    out = sc.transform(np.array([[3.0, 6.0], [1.0, 2.0]]))
    assert np.allclose(out, [[1.0, 1.0], [0.0, 0.0]])
