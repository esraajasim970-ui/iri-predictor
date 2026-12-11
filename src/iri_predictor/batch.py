"""City presets, batch forecasting and the prospective forecast log."""
import os
import csv
import numpy as np
import pandas as pd
from .config import BATCH_COLS, BATCH_NOTES, FIELDS, HIGH_IRI, PRESET_CITIES, PRESET_DATA, PRESET_SOURCE, PRESET_SOURCE_BASRA, PROSPECTIVE_HORIZONS, SITE_DEFAULTS
from .core import CLIMATE_KEYS, classify_iri, clip_climate, parse_inputs, range_warnings

def write_preset_template(path):
    """Create the climate-presets file (only if it does not exist) with the station values of PRESET_DATA and blank rows for other
    cities. Rows with a blank value are ignored by the program, so the file can be filled city by city. 'source' is free text for the origin of the numbers."""
    if os.path.exists(path):
        return False
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["city", "mat", "t_hot", "precip", "hum", "source"])
        for city, mat, t_hot, precip, hum, cls in PRESET_DATA:
            src = PRESET_SOURCE_BASRA if city == "Basra" else PRESET_SOURCE
            w.writerow([city, mat, t_hot, precip, hum, f"{src}; class T/P/RH {cls}"])
        for c in PRESET_CITIES[len(PRESET_DATA):]:
            w.writerow([c, "", "", "", "", ""])
    return True

def load_climate_presets(path):
    """city -> dict(mat, t_hot, precip, hum). Rows without a city or without mat, t_hot and precip are skipped."""
    out = {}
    if not os.path.exists(path):
        return out
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip().lower() for c in df.columns]
    for _, r in df.iterrows():
        city = str(r.get("city", "")).strip()
        if not city or city.lower() == "nan":
            continue
        vals = {k: pd.to_numeric(r.get(k), errors="coerce") for k in ("mat", "t_hot", "precip", "hum")}
        if any(pd.isna(vals[k]) for k in ("mat", "t_hot", "precip")):
            continue
        out[city] = {k: (None if pd.isna(v) else float(v)) for k, v in vals.items()}
    return out

def write_batch_template(path):
    """Excel template for the batch forecast: sheet 'Data' (one example row) and sheet 'Columns' (what each column means)."""
    ex = dict(section_id="Example-1", city="", age=4, iri=2.1, iri0=1.2, kesal=600, esal="", mat=SITE_DEFAULTS["mat"], t_hot=SITE_DEFAULTS["t_hot"],
              precip=SITE_DEFAULTS["precip"], hum="", ac=150, base=250, sub=200, horizon=5)
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame([ex], columns=BATCH_COLS).to_excel(xw, sheet_name="Data", index=False)
        pd.DataFrame({"column": list(BATCH_NOTES), "meaning": list(BATCH_NOTES.values())}).to_excel(xw, sheet_name="Columns", index=False)

def batch_forecast(P, df, presets=None, default_h=5.0, floor=True):
    """One forecast per row of df (columns as in BATCH_COLS). Same rules as the Forecast tab: range warnings, climate outside the
    LTPP range replaced by the nearest edge of the LTPP range, no value below the latest IRI when floor is True. Returns a DataFrame with one row per input row."""
    presets = presets or {}
    low = {k.lower(): v for k, v in presets.items()}
    df = df.copy(); df.columns = [str(c).strip().lower() for c in df.columns]
    rows = []
    for i, r in df.iterrows():
        sid = r.get("section_id"); sid = f"row {i + 2}" if (sid is None or pd.isna(sid)) else str(sid)
        txt = lambda k: "" if (k not in r.index or pd.isna(r[k])) else str(r[k])
        raw = {k: txt(k) for k in [f[0] for f in FIELDS]}
        raw["horizon"] = txt("horizon") or f"{default_h:g}"; raw["history"] = ""
        city = txt("city").strip(); notes = []
        if city:
            p = low.get(city.lower())
            if p is None:
                rows.append(dict(section_id=sid, city=city, status=f"ERROR: city '{city}' is not in the presets file (or its row is incomplete)")); continue
            for k in CLIMATE_KEYS:
                if raw[k] == "" and p.get(k) is not None:
                    raw[k] = f"{p[k]:g}"
        known = raw["iri"] != ""
        cur, _hist, h, errs = parse_inputs(raw, P.HMAX, P.K, known_iri=known)
        if errs:
            rows.append(dict(section_id=sid, city=city, status="ERROR: " + "; ".join(errs))); continue
        if not known and getattr(P, "A", None) is None:
            rows.append(dict(section_id=sid, city=city, status="ERROR: the level model (no IRI) is not available in this model folder")); continue
        warns = range_warnings({k: v for k, v in cur.items() if known or k != "iri"}, P.ranges)
        cur_user = dict(cur)
        cur, clipped = clip_climate(cur, P.ranges)
        dts = np.array([h], dtype=float)
        try:
            if known:
                o = P.predict(cur, None, dts=dts); xg, ls = float(o.XGBoost.iloc[0]), float(o.LSTM.iloc[0]); now = float(cur["iri"])
                if floor:
                    xg, ls = max(xg, now), max(ls, now)
                hw = P.half_width(dts); hw = None if hw is None else float(hw[0])
            else:
                o = P.predict_level(cur, dts, True); xg, ls = float(o.XGBoost.iloc[0]), np.nan
                now = float(P.predict_level(cur, [0.0], True).XGBoost.iloc[0]); hw = None
        except Exception as e:
            rows.append(dict(section_id=sid, city=city, status=f"ERROR: {type(e).__name__}: {e}")); continue
        if warns: notes.append("outside training range: " + "; ".join(warns))
        if clipped: notes.append("climate replaced by the nearest LTPP edge: " + "; ".join(clipped))
        if not known: notes.append("no measured IRI: level model, LOW reliability")
        if known and cur["iri"] > HIGH_IRI: notes.append("IRI above 99% of training data")
        rows.append(dict(section_id=sid, city=city, mode="known IRI" if known else "estimated (no IRI)", age=cur_user["age"], horizon_years=h,
                         IRI_now=now, XGBoost=xg, LSTM=ls, change_XGBoost=xg - now,
                         low80=np.nan if hw is None else xg - hw, high80=np.nan if hw is None else xg + hw,
                         condition_FHWA=classify_iri(xg, "intl")[0], condition_Directorate=classify_iri(xg, "iraq")[0],
                         status="OK", notes=" | ".join(notes)))
    return pd.DataFrame(rows)

def load_iraq_rows(path):
    """Read sheet 'Data' of the Iraqi data file (row 2 under the header is the units row and is skipped)."""
    df = pd.read_excel(path, sheet_name="Data", skiprows=[1])
    df = df.dropna(subset=["section_id", "date", "iri"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)

def row_to_cur(r):
    g = lambda k, d=None: (d if (k not in r or pd.isna(r[k])) else float(r[k]))
    return dict(age=g("age", 0.0), iri=g("iri"), iri0=g("iri0", g("iri")), esal=g("esal_cum_million", 0.0),
                kesal=g("kesal_annual"), mat=g("mat"), t_hot=g("t_hot"), precip=g("precip"),
                hum=g("hum"), ac=g("ac"), base=g("base", 0.0), sub=g("sub", 0.0))

def prospective_forecast(P, df, horizons=PROSPECTIVE_HORIZONS):
    """Frozen forecast from the FIRST measurement of every section, with the uncalibrated LTPP model.
    Climate outside the LTPP range is replaced by the nearest edge of the LTPP range (same rule as the main window)."""
    rows = []
    first = df.sort_values("date").groupby("section_id", as_index=False).first()
    for _, r in first.iterrows():
        cur = row_to_cur(r)
        cur, _ = clip_climate(cur, P.ranges)
        out = P.predict(cur, None, dts=np.array(horizons, dtype=float))
        hw = P.half_width(out.horizon_years.values)
        for i, o in out.reset_index(drop=True).iterrows():
            rows.append(dict(section_id=r["section_id"], start_date=r["date"].strftime("%Y-%m-%d"),
                             iri_start=cur["iri"], horizon_years=o.horizon_years,
                             forecast_date=(r["date"] + pd.Timedelta(days=365.25 * o.horizon_years)).strftime("%Y-%m-%d"),
                             persistence=cur["iri"], XGBoost=o.XGBoost, LSTM=o.LSTM,
                             low80=np.nan if hw is None else o.XGBoost - hw[i],
                             high80=np.nan if hw is None else o.XGBoost + hw[i],
                             XGBoost_condition=classify_iri(float(o.XGBoost), "iraq")[0],
                             XGBoost_condition_FHWA=classify_iri(float(o.XGBoost), "intl")[0]))
    return pd.DataFrame(rows)

def compare_with_frozen(P, frozen, df):
    """Compare the frozen forecast with LATER measurements (rows of df after the first date of each section).
    The frozen forecast is interpolated linearly in time between the horizons 0 (= start IRI) and 1..5 years."""
    res = []
    for sid, g in df.sort_values("date").groupby("section_id"):
        f = frozen[frozen.section_id == sid].sort_values("horizon_years")
        if f.empty or len(g) < 2:
            continue
        d0 = g.iloc[0]["date"]; i0 = float(g.iloc[0]["iri"])
        xs = np.concatenate([[0.0], f.horizon_years.values]); ys = np.concatenate([[i0], f.XGBoost.values])
        for _, r in g.iloc[1:].iterrows():
            dt = (r["date"] - d0).days / 365.25
            if dt <= 0 or dt > xs.max():
                continue
            pred = float(np.interp(dt, xs, ys))
            res.append(dict(section_id=sid, date=r["date"].strftime("%Y-%m-%d"), dt_years=dt, measured=float(r["iri"]),
                            frozen_XGBoost=pred, persistence=i0, error_XGBoost=pred - float(r["iri"]),
                            error_persistence=i0 - float(r["iri"])))
    return pd.DataFrame(res)

def frozen_at_date(frozen, when):
    """What the FROZEN forecast says for a given date (default: today). Linear in time between the start IRI (year 0) and the horizons 1..5.
    Uses only the saved frozen file, so nothing is recomputed or re-tuned."""
    when = pd.Timestamp(when); rows = []
    for sid, f in frozen.sort_values("horizon_years").groupby("section_id"):
        d0 = pd.Timestamp(f.iloc[0]["start_date"]); i0 = float(f.iloc[0]["iri_start"])
        dt = (when - d0).days / 365.25
        xs = np.concatenate([[0.0], f.horizon_years.values])
        if dt < 0 or dt > xs.max():
            rows.append(dict(section_id=sid, start_date=d0.strftime("%Y-%m-%d"), date=when.strftime("%Y-%m-%d"), years_since_start=dt,
                             note="outside the frozen horizons (0 to 5 years)")); continue
        itp = lambda col, y0: float(np.interp(dt, xs, np.concatenate([[y0], f[col].values])))
        x = itp("XGBoost", i0)
        rows.append(dict(section_id=sid, start_date=d0.strftime("%Y-%m-%d"), date=when.strftime("%Y-%m-%d"), years_since_start=dt,
                         iri_start=i0, expected_XGBoost=x, low80=itp("low80", i0), high80=itp("high80", i0), expected_LSTM=itp("LSTM", i0),
                         persistence=i0, expected_condition=classify_iri(x, "iraq")[0], expected_condition_FHWA=classify_iri(x, "intl")[0], note=""))
    return pd.DataFrame(rows)

def summarize_comparison(c):
    if c.empty:
        return "No later measurement found yet (the file has only the first measurement)."
    rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
    ma = lambda e: float(np.mean(np.abs(e)))
    return (f"Pairs compared: {len(c)} (sections: {c.section_id.nunique()}).\n"
            f"Frozen XGBoost : MAE = {ma(c.error_XGBoost):.3f}, RMSE = {rm(c.error_XGBoost):.3f}, bias = {c.error_XGBoost.mean():+.3f} m/km\n"
            f"Persistence    : MAE = {ma(c.error_persistence):.3f}, RMSE = {rm(c.error_persistence):.3f}, bias = {c.error_persistence.mean():+.3f} m/km\n"
            f"(negative bias = the model under-predicts; the model was NOT calibrated to Iraq.)")
