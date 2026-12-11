# IRI Predictor

A desktop decision-support tool that forecasts the International Roughness Index (IRI) of asphalt pavements.
Two models are trained on pairs of visits from the same pavement life cycle in the Long-Term Pavement Performance (LTPP) programme:
a monotone-constrained XGBoost model with an 80% split-conformal prediction range, and an LSTM.

## Features
- Forecast for a horizon of 0.25 to 10 years from the latest measured IRI, with condition class (FHWA scale and the Iraqi Roads and Bridges Directorate scale).
- A level model that estimates the present and future IRI when no recent measurement exists (lower accuracy).
- SHAP explanation of each forecast and a table of the stability of the importance ranking.
- Warnings for inputs outside the training range, for hot climates and for long ages.
- Scenario comparison, batch forecasting from Excel, saved projects, PDF and Word reports.
- Climate presets for 11 Iraqi cities from quality-controlled station data of the Iraqi Meteorological Organization and Seismology (2010-2025; Basra 2022-2025), with a quality class for each city.
- A local-calibration procedure with a pre-specified decision rule, and a prospective-forecast log.
- A Validity window that reports the gain over "no change" under different validation tests.

## Installation
```
pip install -r requirements.txt
```
Python 3.10 or later is recommended. Tkinter must be available (it is included in the standard Windows installer of Python).

## Run
```
set PYTHONPATH=src
python -m iri_predictor.app
```
The models are read from the `models` folder of the repository.

## Scaler file
The LSTM input scaler is stored as `models/lstm_scaler.json`. `python tools/convert_scaler.py` regenerates it from `lstm_scaler.pkl` (requires scikit-learn and joblib). If the JSON file is absent, the program falls back to the pickle.

## Tests
```
python -m pytest
```
The `src` folder is added to the import path by `pytest.ini`.

## Data
The LTPP data are public (FHWA InfoPave, Standard Data Release 40) and are not redistributed here.

## Limitations
The models are trained on LTPP sections in the United States and Canada and have not been validated on Iraqi roads.
In a hot-climate hold-out test the forecast improved on "no change" by only about 1%; for hot sites the forecast should be read as a rough trend.

## Citation
See `CITATION.cff`.

## License
MIT, see `LICENSE`.
