"""Local calibration with a decision rule fixed in advance."""
import os
import json
import numpy as np
import pandas as pd
from .core import clip_climate
from .batch import row_to_cur

# ----------------------------------------------------------------- local calibration
LOCAL_N_EXTRA, LOCAL_LR, LOCAL_SENS = 10, 0.05, (5, 20, 40)   # fixed in advance; the number of extra trees is not chosen from test results
LOCAL_MIN_GAIN = 5.0          # a method is called supported only if it beats the uncalibrated model by at least this percentage (pooled RMSE) ...
                              # ... and is not worse than it in any test unit

def build_local_pairs(P, df):
    """All pairs of measurements (start, later) of the same section, 0.25 to HMAX years apart, as rows of model features plus the observed change.
    Climate outside the LTPP range is replaced by the nearest edge of the LTPP range (same rule as the main window). Weight of a pair = 1/sqrt(pairs of its section)."""
    parts = []
    for sid, g in df.sort_values("date").groupby("section_id"):
        g = g.reset_index(drop=True); pr = []
        for i in range(len(g) - 1):
            for j in range(i + 1, len(g)):
                dt = (g.loc[j, "date"] - g.loc[i, "date"]).days / 365.25
                if 0.25 <= dt <= P.HMAX:
                    pr.append((i, j, dt))
        for i, j, dt in pr:
            cur, _ = clip_climate(row_to_cur(g.loc[i]), P.ranges)
            f = P._xgb_frame(cur, [dt]).iloc[0].to_dict()
            f.update(section_id=sid, group=str(sid).split("_")[0], delta=float(g.loc[j, "iri"]) - float(g.loc[i, "iri"]), w=1.0 / np.sqrt(len(pr)))
            parts.append(f)
    return pd.DataFrame(parts)

def local_data_report(P, df, pairs):
    """Plain-language summary of what the local data file contains and what the calibration needs.
    Returns (ok, text). Needs: at least 2 groups (or 3 sections) that each have pairs of measurements 0.25 to HMAX years apart."""
    n_rows, n_sec = len(df), df["section_id"].nunique()
    per = df.groupby("section_id").size()
    n_multi = int((per >= 2).sum())
    n_pairs = len(pairs)
    n_pair_sec = int(pairs["section_id"].nunique()) if n_pairs else 0
    n_pair_grp = int(pairs["group"].nunique()) if n_pairs else 0
    ok = n_pairs > 0 and (n_pair_grp >= 2 or n_pair_sec >= 3)
    lines = [f"Data file: {n_rows} measurements from {n_sec} sections.",
             f"Sections with at least 2 measurements: {n_multi}.",
             f"Pairs of measurements of the same section {0.25:g} to {P.HMAX:g} years apart: {n_pairs} (from {n_pair_sec} sections, {n_pair_grp} groups)."]
    if not ok:
        lines.append("")
        lines.append("What is needed: pairs of measurements of the same section, 0.25 to %g years apart, from at least two groups "
                     "(group = text before the first underscore of section_id, e.g. a road or a direction) or from at least three sections." % P.HMAX)
        if n_multi == 0:
            lines.append("Why it fails: every section has only one measurement. Add a later measurement of the same section (same section_id) in the sheet 'Data'.")
        elif n_pairs == 0:
            lines.append("Why it fails: the measurements of each section are less than 0.25 years apart or more than %g years apart. Check the dates." % P.HMAX)
        else:
            lines.append("Why it fails: the pairs come from too few sections or groups to hold out data for testing. Add measurements from more sections.")
    return ok, "\n".join(lines)

def _wrmse(y, p, w):
    return float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w)))

def local_calibration(P, pairs, n_extra=LOCAL_N_EXTRA):
    """Compares, on data held out by group, four ways of using the LTPP model for a local road network:
       M0 unchanged | M1 one correction factor k (local change = k x model change) | M2 one local growth rate per year (no LTPP model)
       | M3 a few extra monotone trees fitted to the local pairs, added to the LTPP model.
    Test units: groups (text before the first underscore of section_id, e.g. a road or a direction) when there are at least two,
    otherwise single sections (at least three). Returns (results table, fitted objects on all pairs, verdict text, scheme text)."""
    import xgboost as xgb
    feats = list(P.XGB_FEATS)
    mono = "(" + ",".join("1" if f in ("dt", "kesal", "esal") else "0" for f in feats) + ")"
    if pairs["group"].nunique() >= 2:
        key, scheme = "group", "leave-one-group-out (group = text before the first underscore of section_id)"
    elif pairs["section_id"].nunique() >= 3:
        key, scheme = "section_id", "leave-one-section-out (only one group found, so single sections are held out)"
    else:
        raise ValueError("At least two groups (for example two roads or two directions) or three sections, each with at least two measurements, are needed.")
    base_pred = lambda D: P.xgb.predict(D[feats])
    k_of = lambda D: float(np.sum(D.w * base_pred(D) * D.delta) / np.sum(D.w * base_pred(D) ** 2))
    b_of = lambda D: float(np.sum(D.w * D.dt * D.delta) / np.sum(D.w * D.dt ** 2))
    def finetune(D, n):
        m = xgb.XGBRegressor(n_estimators=n, learning_rate=LOCAL_LR, max_depth=2, tree_method="hist", monotone_constraints=mono,
                             min_child_weight=1, subsample=1.0, random_state=0)
        m.fit(D[feats], D.delta.values, sample_weight=D.w.values, xgb_model=P.xgb.get_booster())
        return m
    names = ["Persistence (no change)", "M0 LTPP model unchanged", "M1 one factor k", "M2 local growth rate", f"M3 fine-tuned, {n_extra} trees"] \
            + [f"M3 sensitivity, {n} trees" for n in LOCAL_SENS]
    oof = {n: np.full(len(pairs), np.nan) for n in names}; notes = {}
    for u in sorted(pairs[key].unique()):
        te = (pairs[key] == u).values; tr_d, te_d = pairs[~te], pairs[te]
        p0 = base_pred(te_d)
        oof[names[0]][te] = 0.0; oof[names[1]][te] = p0
        oof[names[2]][te] = k_of(tr_d) * p0; oof[names[3]][te] = b_of(tr_d) * te_d.dt.values
        for nm, n in [(names[4], n_extra)] + list(zip(names[5:], LOCAL_SENS)):
            try:
                oof[nm][te] = finetune(tr_d, n).predict(te_d[feats])
            except Exception as e:
                notes[nm] = f"{type(e).__name__}: {e}"
    y, w = pairs.delta.values, pairs.w.values; rows = []
    for u in sorted(pairs[key].unique()):
        te = (pairs[key] == u).values; rp = _wrmse(y[te], 0.0, w[te])
        for nm in names:
            p = oof[nm][te]
            if np.isnan(p).any(): continue
            r = _wrmse(y[te], p, w[te])
            rows.append(dict(test_unit=u, method=nm, pairs=int(te.sum()), RMSE=r, bias=float(np.sum(w[te] * (p - y[te])) / np.sum(w[te])),
                             gain_vs_persistence_pct=100 * (1 - r / rp) if rp > 0 else np.nan))
    R = pd.DataFrame(rows)
    pooled = {}
    for nm in names:
        if np.isnan(oof[nm]).any(): continue
        pooled[nm] = _wrmse(y, oof[nm], w)
        R = pd.concat([R, pd.DataFrame([dict(test_unit="ALL (pooled)", method=nm, pairs=len(y), RMSE=pooled[nm],
                       bias=float(np.sum(w * (oof[nm] - y)) / np.sum(w)), gain_vs_persistence_pct=100 * (1 - pooled[nm] / pooled[names[0]]))])], ignore_index=True)
    # verdict, decided by the rule fixed above
    m0 = pooled[names[1]]; lines = []; supported = None
    for nm in names[2:5]:
        if nm not in pooled: lines.append(f"{nm}: could not be computed ({notes.get(nm, 'unknown reason')})."); continue
        per = R[(R.method == nm) & (R.test_unit != "ALL (pooled)")].set_index("test_unit").RMSE
        per0 = R[(R.method == names[1]) & (R.test_unit != "ALL (pooled)")].set_index("test_unit").RMSE
        gain = 100 * (1 - pooled[nm] / m0); worse = [u for u in per.index if per[u] > per0[u]]
        ok = gain >= LOCAL_MIN_GAIN and not worse
        lines.append(f"{nm}: pooled RMSE {pooled[nm]:.3f} vs {m0:.3f} for the unchanged model ({gain:+.1f}%); "
                     + ("supported." if ok else "NOT supported" + (f" (worse in: {', '.join(map(str, worse))})" if worse else " (gain below the threshold)") + "."))
        if ok and (supported is None or pooled[nm] < pooled[supported]): supported = nm
    verdict = ("Result: " + (f"{supported} improves on the unchanged model under the rule fixed in advance (gain of at least {LOCAL_MIN_GAIN:g}% and not worse in any test unit)."
               if supported else "no method is supported; keep using the unchanged LTPP model for this data.")
               + "\n" + "\n".join(lines))
    fit = dict(k=k_of(pairs), b_per_year=b_of(pairs), supported=supported)
    try:
        fit["model"] = finetune(pairs, n_extra)
    except Exception as e:
        fit["model"] = None; notes[names[4]] = f"{type(e).__name__}: {e}"
    fit["notes"] = notes; fit["n_extra"] = n_extra
    return R, fit, verdict, scheme

def write_calibration_report(out, R, fit, verdict, scheme, pairs):
    """Readable report of the local calibration (Word file; an HTML file that Word can open if python-docx is not installed).
    Returns the path of the file written."""
    import datetime
    pool = R[R.test_unit == "ALL (pooled)"]
    units = R[R.test_unit != "ALL (pooled)"]
    head = ["Method", "RMSE (m/km)", "Bias (m/km)", "Gain vs no-change (%)"]
    rows = [[r.method, f"{r.RMSE:.3f}", f"{r.bias:+.3f}", f"{r.gain_vs_persistence_pct:+.1f}"] for r in pool.itertuples()]
    intro = (f"Report date: {datetime.date.today():%Y-%m-%d}. Local pairs of measurements: {len(pairs)} from {pairs.section_id.nunique()} sections. "
             f"Evaluation scheme: {scheme}.")
    params = (f"Fitted on all local pairs after the held-out evaluation: correction factor k = {fit['k']:.3f} (M1); local growth rate b = {fit['b_per_year']:.3f} m/km per year (M2); "
              f"{fit['n_extra']} extra monotone trees (M3, learning rate {LOCAL_LR:g}).")
    rule = f"Rule fixed in advance: a method is called supported only if its pooled RMSE gain over the unchanged model is at least {LOCAL_MIN_GAIN:g}% and it is not worse in any test unit."
    caution = ("Short intervals can differ by about the size of the measurement error of the device (around 0.1 m/km), so small gains are not conclusive. "
               "The calibrated result is valid only for conditions similar to the local data.")
    try:
        import docx
        from docx.shared import Pt
        d = docx.Document()
        st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
        d.add_heading("Local calibration of the IRI forecasting model", level=1)
        for t in (intro,):
            d.add_paragraph(t)
        d.add_heading("Pooled result on held-out data", level=2)
        tb = d.add_table(rows=1, cols=len(head)); tb.style = "Table Grid"
        for i, h in enumerate(head): tb.rows[0].cells[i].text = h
        for r in rows:
            cells = tb.add_row().cells
            for i, v in enumerate(r): cells[i].text = v
        d.add_heading("Conclusion", level=2); d.add_paragraph(verdict); d.add_paragraph(rule)
        d.add_heading("Fitted values", level=2); d.add_paragraph(params)
        if len(units):
            d.add_heading("Results by test unit", level=2)
            cols = ["test_unit", "method", "RMSE", "bias"]
            cols = [c for c in cols if c in units.columns]
            t2 = d.add_table(rows=1, cols=len(cols)); t2.style = "Table Grid"
            for i, c in enumerate(cols): t2.rows[0].cells[i].text = c
            for r in units.itertuples():
                cells = t2.add_row().cells
                for i, c in enumerate(cols):
                    v = getattr(r, c); cells[i].text = f"{v:.3f}" if isinstance(v, float) else str(v)
        d.add_heading("Caution", level=2); d.add_paragraph(caution)
        fn = os.path.join(out, "local_calibration_report.docx"); d.save(fn)
    except ImportError:
        import html
        h = ["<html><head><meta charset='utf-8'><style>body{font-family:'Times New Roman';font-size:12pt}table{border-collapse:collapse}td,th{border:1px solid #000;padding:4px}</style></head><body>",
             "<h1>Local calibration of the IRI forecasting model</h1>", f"<p>{html.escape(intro)}</p>", "<h2>Pooled result on held-out data</h2><table>",
             "<tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in head) + "</tr>"]
        h += ["<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>" for r in rows]
        h += ["</table>", "<h2>Conclusion</h2>", f"<p>{html.escape(verdict)}</p><p>{html.escape(rule)}</p>",
              "<h2>Fitted values</h2>", f"<p>{html.escape(params)}</p>", "<h2>Caution</h2>", f"<p>{html.escape(caution)}</p></body></html>"]
        fn = os.path.join(out, "local_calibration_report.html")
        with open(fn, "w", encoding="utf-8") as fh: fh.write("\n".join(h))
    return fn

def save_local_calibration(folder, R, fit, verdict, scheme, pairs):
    """Writes the results to a NEW folder; nothing that already exists is overwritten or changed."""
    import datetime
    out = os.path.join(folder, f"local_calibration_{datetime.datetime.now():%Y%m%d_%H%M}")
    os.makedirs(out, exist_ok=False)
    R.round(4).to_csv(os.path.join(out, "local_calibration_results.csv"), index=False, encoding="utf-8-sig")
    meta = dict(k=fit["k"], b_per_year=fit["b_per_year"], n_extra_trees=fit["n_extra"], learning_rate_extra=LOCAL_LR, pairs=int(len(pairs)),
                sections=int(pairs.section_id.nunique()), test_scheme=scheme, supported_method=fit["supported"], verdict=verdict,
                rule=f"supported = pooled gain over the unchanged model >= {LOCAL_MIN_GAIN:g}% and not worse in any test unit",
                failed=fit["notes"], note="Fitted on all local pairs after the held-out evaluation; valid only for conditions similar to the local data.")
    with open(os.path.join(out, "local_calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    if fit.get("model") is not None:
        fit["model"].get_booster().save_model(os.path.join(out, "xgb_iri_local_finetuned.json"))
    try:
        write_calibration_report(out, R, fit, verdict, scheme, pairs)
    except Exception as e:                                  # the report is an extra; the results files above are already saved
        with open(os.path.join(out, "report_error.txt"), "w", encoding="utf-8") as fh: fh.write(f"{type(e).__name__}: {e}")
    return out
