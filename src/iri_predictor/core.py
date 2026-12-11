"""Input parsing, validation and IRI condition classes."""
import os
import sys
import numpy as np
from .config import FIELDS, HMIN, OPTIONAL, OPTIONAL_UNKNOWN, SCALES

def classify_iri(v, scale="intl"):
    """returns (name, colour) for an IRI value in m/km on the chosen scale.
    intl (FHWA): below 1.50 Good, 1.50 to 2.68 Fair, above 2.68 Poor.
    iraq (Directorate): below 2 Excellent, 2 to <4 Good, 4 to <6 Fair, 6 to 10 Poor, above 10 Bad"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "", "#555555"
    classes = SCALES[scale]
    for upper, name, col in classes:
        if v < upper or (scale == "iraq" and name == "Poor" and abs(v - 10.0) < 1e-9):
            return name, col
    return classes[-1][1], classes[-1][2]


# ----------------------------------------------------------------- pure helpers (no GUI / no models)
# Arabic-Indic digits, decimal separator (U+066B), Arabic comma (U+060C) and comma are mapped to ASCII
_AR = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669\u066b\u060c,", "0123456789...")

def to_float(text):
    """'3.5' with Arabic-Indic digits, '3,5' or '3.5' -> 3.5 ; empty -> None"""
    t = str(text).strip().translate(_AR)
    if t == "":
        return None
    return float(t)

def parse_inputs(raw, hmax, kmax, known_iri=True):
    """raw: dict key -> text (plus 'horizon' and 'history'). Returns (cur, hist, horizon, errors)."""
    errors, cur = [], {}
    for key, label, unit, _ in FIELDS:
        try:
            v = to_float(raw.get(key, ""))
        except ValueError:
            errors.append(f"{label}: not a number"); continue
        if v is None:
            if key in OPTIONAL or (not known_iri and key in OPTIONAL_UNKNOWN):
                cur[key] = None
            else:
                errors.append(f"{label}: required")
            continue
        cur[key] = v
    if cur.get("esal") is None and cur.get("kesal") is not None and cur.get("age") is not None:
        cur["esal"] = cur["kesal"] * cur["age"] / 1000.0      # annual (thousand/yr) x age -> million
    if not known_iri:
        cur["iri"] = None                      # current IRI is not used in this mode
    for key in ("age", "iri", "iri0"):
        if key in cur and cur[key] is not None and cur[key] <= 0:
            errors.append(f"{dict((f[0], f[1]) for f in FIELDS)[key]}: must be > 0")
    for key in ("esal", "kesal", "ac", "base", "sub", "precip"):
        if cur.get(key) is not None and cur[key] < 0:
            errors.append(f"{dict((f[0], f[1]) for f in FIELDS)[key]}: cannot be negative")
    if cur.get("hum") is not None and not (0 <= cur["hum"] <= 100):
        errors.append("Relative humidity: must be 0-100")
    try:
        horizon = to_float(raw.get("horizon", ""))
        if horizon is None:
            errors.append("Forecast horizon: required"); horizon = None
        elif not (HMIN <= horizon <= hmax):
            errors.append(f"Forecast horizon: must be between {HMIN} and {hmax:g} years"); horizon = None
    except ValueError:
        errors.append("Forecast horizon: not a number"); horizon = None

    hist = []
    for ln, line in enumerate([l for l in str(raw.get("history", "")).splitlines() if l.strip()], 1):
        parts = [p for p in line.replace(";", ",").split(",")]
        try:
            vals = [to_float(p) for p in parts]
            if len(vals) != 3 or any(v is None for v in vals):
                raise ValueError
        except ValueError:
            errors.append(f"Previous visit, line {ln}: write  age, IRI, ESAL(million)"); continue
        hist.append(dict(age=vals[0], iri=vals[1], esal=vals[2]))
    if not known_iri:
        hist = []
    if len(hist) > kmax - 1:
        errors.append(f"Previous visits: at most {kmax - 1} lines are used")
        hist = hist[-(kmax - 1):]
    ages = [h["age"] for h in hist]
    if ages != sorted(ages) or (cur.get("age") is not None and ages and ages[-1] >= cur["age"]):
        errors.append("Previous visits must be oldest first and earlier than the pavement age entered")
    return cur, hist, horizon, errors

def range_warnings(cur, ranges):
    """Warn (not block) when an input is outside the range the models were trained on."""
    out = []
    for key, label, unit, _ in FIELDS:
        v = cur.get(key)
        if v is None or key not in ranges:
            continue
        lo, med, hi = ranges[key]
        if v < lo or v > hi:
            out.append(f"{label} = {v:g} {unit} is outside the training range [{lo:.3g}, {hi:.3g}]")
    return out

CLIMATE_KEYS = ("mat", "t_hot", "precip", "hum")

def clip_climate(cur, ranges):
    """Trees cannot extrapolate: beyond the LTPP range the forecast stays at the value of the range edge.
    A climate input outside the LTPP range is therefore replaced by the nearest edge of that range (the closest climate the
    models have seen) before it is given to the models; the effect of the part beyond the edge is not in the forecast and
    local calibration must supply it. Returns (new_cur, list_of_notes)."""
    new, notes = dict(cur), []
    for k in CLIMATE_KEYS:
        v = cur.get(k)
        if v is None or k not in ranges:
            continue
        lo, med, hi = ranges[k]
        if v > hi or v < lo:
            new[k] = hi if v > hi else lo
            notes.append(f"{k} {v:g} -> LTPP {'maximum' if v > hi else 'minimum'} {new[k]:.3g}")
    return new, notes

def fmt_range(v):
    """plain number for the help text (no scientific notation)"""
    v = float(v)
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}".rstrip("0").rstrip(".")


def horizon_class(h):
    return "short-term" if h <= 2 else ("medium-term" if h <= 5 else "long-term")

def default_dir():
    """Folder offered first by the open and save dialogs: the user's Documents folder (the home folder if it does not exist).
    Without it, Windows may offer the start folder of the program, which can be a system folder where files cannot be saved."""
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return docs if os.path.isdir(docs) else os.path.expanduser("~")

def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    return root if os.path.isdir(os.path.join(root, "models")) else here
