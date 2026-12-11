import os

import pandas as pd
import pytest

from iri_predictor import batch, core
from iri_predictor.model import Predictor

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MODELS, "model_config.json")), reason="model files not found")


@pytest.fixture(scope="module")
def predictor():
    return Predictor(MODELS)


def _default_case():
    raw = dict(age="5.82", iri="1.11", iri0="0.963", esal="0.9894", kesal="170", mat="27.4", t_hot="40", precip="159",
               hum="", ac="175", base="198", sub="152", horizon="5", history="")
    cur, hist, horizon, errors = core.parse_inputs(raw, 10.0, 5)
    assert errors == []
    return cur, hist, horizon


def test_reference_forecast_at_five_years(predictor):
    cur, hist, horizon = _default_case()
    cur, _ = core.clip_climate(cur, predictor.ranges)
    out = predictor.predict(cur, hist, dts=[horizon])
    # climate outside the LTPP range is replaced by the nearest edge of the range (mat 27.4 -> 24.3, t_hot 40 -> 35.4)
    assert round(float(out.XGBoost.iloc[0]), 2) == 1.30
    assert round(float(out.LSTM.iloc[0]), 2) == 1.36


def test_forecast_does_not_decrease_with_horizon(predictor):
    cur, hist, _ = _default_case()
    cur, _ = core.clip_climate(cur, predictor.ranges)
    out = predictor.predict(cur, hist, dts=[1.0, 2.0, 3.0, 5.0, 8.0])
    assert (out.XGBoost.diff().dropna() >= -1e-9).all()


def test_batch_template_round_trip(predictor, tmp_path):
    path = tmp_path / "template.xlsx"
    batch.write_batch_template(str(path))
    df = pd.read_excel(path, sheet_name="Data")
    res = batch.batch_forecast(predictor, df)
    assert len(res) == 1
    assert not str(res.iloc[0].get("status", "")).startswith("ERROR")
