"""Constants, input fields and help texts."""

APP_VERSION = "v12 (December 2026)"

AUTHOR = "Esraa Jassim"
DEPT = "Highway and Transportation Department"
UNIV = "Mustansiriyah University"
SUPERVISOR = "Supervisor: Dr. Ahmed Mancy"
AUDIENCE = "A decision-support and learning tool for road agencies, highway engineers and civil engineering students"

IRI_NOW = "Latest measured IRI"      # wording used everywhere in the window (change it here if needed)

# key, label, unit, hint
FIELDS = [
    ("age",    "Age at the IRI measurement",       "years", "age of the pavement on the day the latest IRI was measured"),
    ("iri",    IRI_NOW,                        "m/km",         "roughness from the most recent survey of this section"),
    ("iri0",   "Initial IRI (after construction/treatment)", "m/km", "first IRI after the last major treatment"),
    ("esal",   "Cumulative ESAL (auto = annual x age)", "million", "total ESAL since opening; calculated from annual ESAL x age, type a number to override"),
    ("kesal",  "Annual ESAL",                  "thousand/yr",  "current yearly traffic load"),
    ("mat",    "Mean annual air temperature",  "°C",           ""),
    ("t_hot",  "Hottest-month temperature",    "°C",           "mean temperature of the hottest month"),
    ("precip", "Annual precipitation",         "mm/yr",        ""),
    ("hum",    "Relative humidity (optional)", "%",            "leave empty if unknown"),
    ("ac",     "Asphalt layer thickness",      "mm",           ""),
    ("base",   "Base layer thickness",         "mm",           ""),
    ("sub",    "Subbase layer thickness",      "mm",           ""),
]
HELP = {
    "age": "Age of the pavement ON THE DAY the latest IRI was measured (years since the road opened, or since its last major treatment).\nExample: opened in 2022 and the IRI was measured in 2026 -> 4. If the measurement is older than today, use the age at that measurement, and add the gap to the forecast horizon.",
    "iri": "IRI from the most recent roughness survey of this section, in m/km. Lower is smoother: about 1 = very smooth, 2-3 = fair, above 4 = rough.\nIf there is no recent measurement, choose 'I don't have one' above.",
    "iri0": "IRI measured right after the road was opened or after its last major treatment, in m/km. It is normally recorded at handover.",
    "esal": "Total equivalent standard axle loads (ESAL) since opening, in millions.\nCalculated automatically as annual ESAL x age. Type a number only if you have a measured total (then press Reset to go back to automatic).",
    "kesal": "Average ESAL per year in the design lane, in thousands (300 = 300,000 ESAL per year).\nEstimate it from traffic counts x percentage of trucks x truck factor.",
    "mat": "Long-term average air temperature of the site over the whole year, in degrees C (nearest weather station, not a forecast). The box is pre-filled with an example value for a hot Iraqi climate; replace it with the value of your site.\nNOTE: the models were trained on North American (LTPP) climates. If your value is outside the training range shown below, the program replaces it with the typical training value, so the forecast does NOT reflect your real climate.",
    "t_hot": "Average air temperature of the hottest month (for example July), in degrees C. Pre-filled with an example value for a hot Iraqi climate.\nIf it is above the training range shown below, it is replaced by the typical training value (the forecast does not see the extra heat).",
    "precip": "Total rainfall per year in mm, long-term average. Pre-filled with an example value for a hot Iraqi climate.\nValues outside the training range shown below are replaced by the typical training value.",
    "hum": "Average relative humidity in percent. Optional: leave it empty if unknown.",
    "ac": "Total thickness of the asphalt layers (wearing + binder + asphalt base) in mm.",
    "base": "Thickness of the unbound or stabilised base layer under the asphalt, in mm.",
    "sub": "Thickness of the subbase layer under the base, in mm.",
    "horizon": "Years AFTER the pavement age entered above (the age at the IRI measurement).\nExample: IRI measured 2 years ago and you want the IRI 5 years from today -> enter 7.\nIf there is no measurement, the age above is today's age. Allowed range is shown below the box.",
    "history": "Optional, used only by LSTM. Earlier IRI visits of the same section, one per line, oldest first:\nage, IRI, cumulative ESAL (million).   Example:  2, 1.35, 0.4",
    "mode_known": "Choose this when the section has a recent IRI measurement. Both models (XGBoost and LSTM) are then available and the forecast is more accurate.",
    "mode_unknown": "Choose this when there is no recent measurement. A separate XGBoost model estimates the present IRI and the future IRI. Accuracy is LOWER; treat it as a rough trend.",
    "xgb": "Main model (gradient-boosted trees). In section-wise cross-validation it was more accurate than the LSTM at every horizon. Predicted IRI at the chosen horizon.",
    "lstm": "Second model, a neural network that also uses earlier visits. Predicted IRI at the chosen horizon. Not available when the latest IRI is unknown.",
    "predict": "Run both models with the data entered on the left (keyboard shortcut: Enter).",
    "shap": "Shows which inputs push the XGBoost forecast up (red) or down (blue), in m/km. It explains the model, it does not prove a cause. The share in brackets is the part of each input's SHAP variance that comes from differences between road sections.",
    "export": "Save the inputs and the forecast table to a CSV file that opens in Excel.",
    "reset": "Put all boxes back to their default values (pre-filled example Iraqi climate, automatic cumulative ESAL).",
    "prosp": "Reads Iraq_calibration_data.xlsx (next to the program), makes the forecast for 1-5 years for every segment with the uncalibrated model, and saves it to a NEW dated CSV so it can be compared with the next measurement.",
    "today": "Reads a saved frozen forecast and shows what it expects for TODAY's date (interpolated in time), with its 80% range. Use it to see the prediction before the new measurement is taken.",
    "calib": "Needs local measurements (at least two per section, from at least two groups such as roads or directions, or three sections). Tests on held-out data whether a local correction beats the unchanged LTPP model, then saves the fitted correction in a new folder. Nothing is overwritten.",
    "compare": "After you add the second measurement to Iraq_calibration_data.xlsx: choose the saved forecast CSV; the program compares it with the measured IRI and with the no-change (persistence) baseline.",
    "keep_a": "Keeps the current forecast as scenario A, so that a second forecast with changed inputs can be compared with it.",
    "compare_a": "Draws scenario A and the current forecast together and lists the inputs that changed.",
    "validity": "Shows how much better the forecast is than keeping the last IRI under different validation tests, and where it is weak.",
    "about": "Information about the models, their accuracy and their limits.",
    "batch": "Forecast many sections at once. Choose an Excel (or CSV) file made like the template (one row per section); the program applies the same rules as the Forecast tab and saves a NEW Excel file with one result row per section (forecast, 80% range, FHWA and Directorate condition, notes).",
    "batch_tpl": "Save an empty Excel template for the batch forecast (sheet 'Data' with one example row, sheet 'Columns' explaining every column).",
    "save_proj": "Save the inputs (and the last forecast) to a .iriproj file, so you can come back to this section later.",
    "open_proj": "Open a saved .iriproj file: the boxes are filled again and the forecast is recomputed.",
    "report": "Save a report of the current forecast: PDF (always one A4 page) or Word. It has the inputs, the result, the forecast curve, the SHAP chart and a short explanation. Press Predict first.",
    "city": "Fills the three climate boxes (and humidity if given) from the file iraq_climate_presets.csv next to the program. Rows with blank values are ignored; add your own cities and their sources in that file (open it with Excel).",
}

OPTIONAL = {"hum", "esal"}
OPTIONAL_UNKNOWN = {"hum", "iri", "esal"}   # optional when the current IRI is unknown
HMIN = 0.25

# IRI condition scales (m/km). Two scales are used on purpose:
#   "intl": FHWA performance-measure thresholds (23 CFR 490.313): Good < 95, Fair 95 to 170, Poor > 170 in/mi; used for the LTPP-based tabs
#   "iraq": scale of the Roads and Bridges Directorate as in the R8B-RW IRI test report legend; used for the Prospective forecast tab (Iraqi road)
IN_PER_MILE_TO_M_PER_KM = 1.0 / 63.36
FHWA_GOOD, FHWA_POOR = 95 * IN_PER_MILE_TO_M_PER_KM, 170 * IN_PER_MILE_TO_M_PER_KM      # 1.499 and 2.683 m/km
SCALES = {
    "intl": [(FHWA_GOOD, "Good", "#2e7d32"), (FHWA_POOR, "Fair", "#b8860b"), (float("inf"), "Poor", "#b71c1c")],
    "iraq": [(2.0, "Excellent", "#2e7d32"), (4.0, "Good", "#1565c0"), (6.0, "Fair", "#b8860b"),
             (10.0, "Poor", "#e65100"), (float("inf"), "Bad", "#b71c1c")],
}
SCALE_TEXT_INTL = "IRI condition (FHWA scale, 23 CFR 490.313): Good < 1.50  |  Fair 1.50 to 2.68  |  Poor > 2.68  (m/km; 95 and 170 in/mi)"
SCALE_TEXT_IRAQ = "IRI condition (Roads and Bridges Directorate scale): Excellent < 2  |  Good 2 to <4  |  Fair 4 to <6  |  Poor 6 to 10  |  Bad > 10  (m/km)"
# default climate = example values for a hot Iraqi climate (long-term averages); the user can overwrite them
SITE_DEFAULTS = {"mat": 27.4, "t_hot": 40.0, "precip": 159.0}


# ------------------------------------------------- climate presets (cities) and batch forecast from a table
PRESET_FILE = "iraq_climate_presets.csv"
PRESET_CITIES = ["Baghdad", "Basra", "Mosul", "Erbil", "Najaf", "Karbala", "Kirkuk", "Nasiriyah", "Amarah", "Ramadi", "Samawah", "Diwaniyah"]

BATCH_COLS = ["section_id", "city", "age", "iri", "iri0", "kesal", "esal", "mat", "t_hot", "precip", "hum", "ac", "base", "sub", "horizon"]
BATCH_NOTES = {
    "section_id": "name or code of the section (free text)",
    "city": "optional: a city of iraq_climate_presets.csv; fills mat, t_hot, precip and hum when they are blank",
    "age": "years, at the IRI measurement (today's age if there is no IRI)",
    "iri": "latest measured IRI, m/km; leave blank if there is no measurement (level model, lower accuracy)",
    "iri0": "initial IRI after construction or the last major treatment, m/km",
    "kesal": "annual ESAL, thousand per year",
    "esal": "optional: cumulative ESAL, million (blank = annual ESAL x age)",
    "mat": "mean annual air temperature, C", "t_hot": "mean temperature of the hottest month, C",
    "precip": "annual precipitation, mm", "hum": "optional: relative humidity, %",
    "ac": "asphalt thickness, mm", "base": "base thickness, mm", "sub": "subbase thickness, mm",
    "horizon": "years after the age entered (blank = the horizon typed in the Forecast tab)",
}


# ------------------------------------------------- prospective (frozen) forecast
PROSPECTIVE_HORIZONS = [1, 2, 3, 4, 5]
IRAQ_FILE = "Iraq_calibration_data.xlsx"


# ----------------------------------------------------------------- GUI
HIGH_IRI = 3.3   # 99th percentile of IRI in LTPP_clean_master_v2 (13,537 visits, 1,245 sections)
