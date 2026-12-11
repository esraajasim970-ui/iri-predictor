"""Explanatory texts, lessons and the factor study."""
import os
import pandas as pd
from .config import FIELDS, HELP, IRI_NOW, SCALE_TEXT_INTL, SCALE_TEXT_IRAQ
from .core import app_dir

SHAP_GREY = {"mat", "t_hot", "t_cold", "precip", "hum", "fi", "ftc"}
# Share of the variance of each input's SHAP values that is explained by differences BETWEEN sections (eta-squared), saved model, 57,223 LTPP forecast pairs
# (C_within_section_decomposition). A high share means the bar mostly tells sections apart; it does not describe how one pavement changes over time.
SHAP_BETWEEN = {"dt": 0.07, "age": 0.20, "rate": 0.39, "iri": 0.70, "iri0": 0.81, "esal": 0.60, "kesal": 0.77,
                "mat": 0.94, "t_hot": 0.93, "precip": 0.95, "hum": 0.85, "ac": 0.92, "base": 0.95, "sub": 0.92}

VALIDITY_ROWS = [   # (test, gain of the monotone XGBoost over "no change" in %, what it tells the user)
    ("Random split of pairs (leaky)", 39.5, "Overstated: the same sections are in training and test"),
    ("Whole life cycles held out", 24.8, "Close to the section-level result"),
    ("Whole sections held out (main estimate)", 24.8, "Forecast for a section the model has not seen"),
    ("   horizon up to 2 years", 7.3, "Little gain over keeping the last IRI"),
    ("   horizon 2 to 5 years", 22.1, ""),
    ("   horizon 5 to 10 years", 26.3, "Most of the value is at long horizons"),
    ("Whole states held out (41 states)", 16.5, "Negative in 9 of 41 states, mostly where IRI hardly changes"),
    ("Hottest quarter of sections held out", 1.0, "Almost no gain: treat forecasts for hot sites as a rough trend"),
    ("Later period held out (temporal split)", 9.2, "Ranged from -28.4 to +9.2 depending on the cutoff"),
    ("Simple mean-rate baseline (reference)", 16.4, "About two thirds of the gain of the boosting models"),
]
VALIDITY_NOTE = ("80% prediction range: covered 79.7% of the measured values on sections not used in fitting "
                 "(80.3% short, 80.1% medium, 78.7% long horizon). It is valid on average over LTPP sections, not for a different network or climate.\n"
                 "Source: validation study on 57,223 forecast pairs from 1,245 LTPP asphalt sections (SDR 40). "
                 "Gain = 100 x (1 - RMSE of the model / RMSE of keeping the last IRI).")

SHAP_STABILITY = [   # (input, mean importance, 5th pct, 95th pct, median rank, share of resamples in top 5)  - 30 section-bootstrap refits, out-of-bag permutation importance, single thread
    ("dt", 0.0637, 0.0553, 0.0704, 1, 1.00),
    ("mat", 0.0189, 0.0111, 0.0290, 2, 1.00),
    ("iri0", 0.0094, 0.0047, 0.0181, 3, 0.70),
    ("iri", 0.0070, 0.0039, 0.0111, 6, 0.47),
    ("base", 0.0067, 0.0040, 0.0118, 6, 0.43),
    ("t_hot", 0.0066, 0.0036, 0.0094, 6, 0.47),
    ("precip", 0.0065, 0.0036, 0.0098, 6.5, 0.43),
    ("ac", 0.0064, 0.0028, 0.0118, 7, 0.27),
    ("hum", 0.0046, 0.0010, 0.0088, 9.5, 0.20),
    ("rate", 0.0043, 0.0021, 0.0065, 9, 0.03),
    ("sub", 0.0033, 0.0015, 0.0052, 11, 0.00),
    ("age", 0.0027, 0.0017, 0.0035, 12, 0.00),
    ("esal", 0.0014, -0.0010, 0.0029, 13, 0.00),
    ("kesal", 0.0009, -0.0025, 0.0035, 14, 0.00),
]
def between_label(k):
    v = SHAP_BETWEEN.get(k)
    return "" if v is None else f"  [{v*100:.0f}% between sections]"

NICE = {"age": "Age", "iri": IRI_NOW, "esal": "Cumulative ESAL", "kesal": "Annual ESAL", "rate": "Deterioration rate",
        "iri0": "Initial IRI", "mat": "Mean annual temp", "t_hot": "Hottest-month temp", "precip": "Precipitation",
        "hum": "Humidity", "ac": "Asphalt thickness", "base": "Base thickness", "sub": "Subbase thickness",
        "dt": "Forecast horizon"}


PROSPECTIVE_INTRO = (
    "Use this tab to test the program on a real road in a way nobody can tamper with.\n"
    "Step 1. Put the first measurement of each segment in Iraq_calibration_data.xlsx (next to the program) and press 'Save frozen forecast'. "
    "The program forecasts 1 to 5 years ahead with the UNCALIBRATED LTPP model and saves the result to a new dated CSV. "
    "Do not edit that file. It is never overwritten: a second save the same day gets a new name.\n"
    "Between the steps: the button 'What does the frozen forecast say for today?' shows what the frozen forecast expects for today's date, "
    "so the prediction is on record before the road is measured again.\n"
    "Step 2. When the second measurement exists, add it to the same Excel file and press 'Compare with new measurement'. "
    "Choose the saved CSV. The program compares the frozen forecast with the measured IRI and with the no-change (persistence) baseline, "
    "and saves a comparison CSV.")

# ---------------------------------------------------------------- Learn tab content (v9)
# "data" texts come from notebook 11 (LTPP, 1,245 sections, change in IRI over 5 years, 10th -> 90th percentile of the factor).
LEARN_BASE_NOTE = ("The curve is the response of the packaged XGBoost model for a typical section (all other inputs at the median of the LTPP training data). "
                   "It shows what the model learned from LTPP, not a measured effect on a particular road.")
LESSONS = [
    dict(key="time", title="Time (forecast horizon)", xlabel="Forecast horizon (years)", unit="years",
         eng="Roughness grows as distress accumulates: cracking, rutting, settlement, patches and potholes. Without maintenance the road never gets smoother "
             "by itself, and the rate of growth depends on the traffic, the structure and the climate.",
         data="CLEAR in the model: the forecast IRI rises with the horizon (the model is forced to do so by a monotone constraint). "
              "In LTPP the typical growth is a few tenths of a m/km over 5 years.",
         limits="Few LTPP sections are older than about 11 years, so long horizons are less certain. Maintenance (overlay, patching) resets roughness and is not in this curve."),
    dict(key="kesal", title="Traffic (annual ESAL)", xlabel="Annual ESAL (thousand per year)", unit="thousand/yr",
         eng="Repeated axle loads cause fatigue cracking in the asphalt and rutting in all layers. Heavy axles do far more damage than light ones "
             "(the ESAL scale expresses this), so more equivalent loads means faster growth of roughness.",
         data="CLEAR but SMALL: from about 18 to about 565 thousand ESAL per year the 5-year IRI change rose by only about 0.03 m/km.",
         limits="Roads with heavy traffic are usually also built thicker, which hides part of the load effect. ESAL estimates are uncertain. "
                "In the program, cumulative ESAL changes together with annual ESAL (annual x age)."),
    dict(key="iri0", title="Initial IRI (construction quality)", xlabel="Initial IRI (m/km)", unit="m/km",
         eng="A road that starts rough stays rough, and a rough surface makes vehicles bounce, which raises the dynamic load on the pavement and speeds up damage. "
             "Smoothness at handover is therefore a quality-control item.",
         data="CLEAR but SMALL: from 0.65 to 1.49 m/km initial IRI the 5-year change rose by about 0.04 m/km.",
         limits="Initial IRI also reflects the construction quality and the type of treatment, so it carries more than smoothness alone."),
    dict(key="ac", title="Asphalt layer thickness", xlabel="Asphalt thickness (mm)", unit="mm",
         eng="A thicker asphalt layer spreads the wheel load over a wider area, lowers the tensile strain at the bottom of the layer (the cause of fatigue cracking) "
             "and protects the base and subgrade.",
         data="CLEAR: from about 94 to 290 mm the 5-year IRI change fell by about 0.06 m/km (thicker = slower growth).",
         limits="Thick sections are normally built for heavy traffic, so the comparison is not between identical roads. Quality of the mix and compaction matter as much as thickness."),
    dict(key="base", title="Base layer thickness", xlabel="Base thickness (mm)", unit="mm",
         eng="The base carries the load to the subgrade and keeps the asphalt supported. A thin or weak base lets the asphalt flex and crack and lets the surface deform.",
         data="CLEAR: from about 74 to 389 mm the 5-year IRI change fell by about 0.04 m/km.",
         limits="The type of base material (granular, treated) is not an input, although it matters a lot."),
    dict(key="sub", title="Subbase layer thickness", xlabel="Subbase thickness (mm)", unit="mm",
         eng="The subbase improves support and drainage over a weak subgrade, and in cold regions it protects against frost.",
         data="UNCLEAR: the curve is not stable (it first falls and then rises) and the uncertainty range includes zero. The data do not settle the effect.",
         limits="Many LTPP sections have no subbase at all, and the thickness is mixed up with the soil and the region."),
    dict(key="mat", title="Climate: mean annual temperature", xlabel="Mean annual temperature (C)", unit="C",
         eng="Cold climates damage pavements through frost heave, freeze-thaw cycles and thermal cracking, all of which raise roughness. "
             "Warm climates have no frost, but speed up ageing and softening of the binder.",
         data="CLEAR, but the direction may surprise you: in LTPP, colder sites got rougher (from about 5 to 20 C the 5-year IRI change fell by about 0.11 m/km).",
         limits="Here temperature stands for the whole region: frost, wet soils and soil type all vary with it, so this is not a pure effect of temperature. "
                "The training range ends below the mean temperature of a hot Iraqi site, so the model cannot show it."),
    dict(key="t_hot", title="Climate: hottest-month temperature", xlabel="Hottest-month temperature (C)", unit="C",
         eng="At high pavement temperature the binder softens: this causes rutting and shoving under slow, heavy traffic, and hot summers also oxidise (age) the binder faster. "
             "This is why a stiffer binder grade is chosen for hot regions.",
         data="UNCLEAR: the model shows a rise above about 27 C, but the direct comparison in the data pointed the other way, so the data do not confirm it.",
         limits="The LTPP range ends at about 35 C, but an Iraqi summer month is hotter (the example values in this program use 40 C). "
                "Outside the range the program replaces the value by the edge of the LTPP range (about 35.4 C), so the model does not see the heat above it. "
                "For hot roads this lesson comes from engineering knowledge, not from these data."),
    dict(key="drain", title="Drainage quality (not a model input)", xlabel="", unit="",
         eng="Water is the main enemy of a pavement. A wet base and subgrade lose stiffness, so the asphalt flexes more under every wheel; water pushed by traffic carries fines out of the base "
             "(pumping), strips the binder from the aggregate and opens potholes, and in cold regions it freezes and heaves. Good drainage means: a proper cross slope and crown, "
             "clean side ditches and culverts, sealed cracks and joints, a free-draining base or edge drains where needed, and a water table kept well below the base.",
         data="NOT A MODEL INPUT: the program has no drainage variable, so it cannot say how much drainage matters for a given road. Annual precipitation is only a rough proxy: "
              "it says how much water falls, not whether the water leaves the pavement.",
         limits="Two roads with the same rainfall can behave very differently if one drains and the other does not. A dry climate does not remove the problem: "
                "short heavy rain on a road without side drainage, or a high water table, can saturate the base. Drainage is a design and maintenance matter, so a forecast from this program "
                "assumes a road with typical drainage and can be too optimistic for a poorly drained one."),
    dict(key="precip", title="Climate: annual precipitation", xlabel="Annual precipitation (mm)", unit="mm",
         eng="Water that enters the pavement weakens the base and the subgrade, causes pumping and stripping of the asphalt and leads to potholes. "
             "Good drainage is the main protection.",
         data="UNCLEAR: the curve goes up and down and the uncertainty range includes zero. The data do not settle the effect.",
         limits="Rainfall is mixed up with temperature and humidity (they move together between regions). A dry climate does not mean no moisture problem: "
                "flooding and a high water table also damage pavements."),
    dict(key="hum", title="Climate: relative humidity", xlabel="Relative humidity (%)", unit="%",
         eng="Humidity is a rough indicator of moisture in the base and subgrade and of how fast water leaves the pavement.",
         data="UNCLEAR: the model and the direct comparison disagree and the curve is irregular.",
         limits="It moves together with precipitation and temperature, so its separate effect cannot be measured here. The box is optional in the program."),
]
CURVE_KEYS = ("time", "kesal", "iri0", "ac", "base")    # factors whose model response is reliable enough to teach with a slider
NOCURVE_TEXT = ("No curve for this factor on purpose. In the LTPP data this factor is mixed up with the region (soil, frost, moisture, design practice), "
                "so the curve the model draws would show the region, not the effect of this factor, and could even point the wrong way. "
                "Learn the effect from the engineering explanation above; the data note tells you how far the LTPP data can confirm it.")
INSTRUCTION_TEXT = ("1. Fill the boxes on the left (climate boxes start with example values; edit them for your site).  "
                    "2. Type the forecast horizon, the years after the age you entered.  3. Press Predict (or Enter).  "
                    "4. Read the predicted IRI and its condition class, the curve with its 80% range, and the table by year.  "
                    "Inputs outside the LTPP range are flagged. Hover over any box for help; the Guide tab explains everything.")

ROAD_NOTE = ("A schematic of the road you entered, drawn after Predict: the layers (thicknesses of the inputs, in proportion to each other; the total depth is exaggerated against the width and length) "
             "and the surface now and after the forecast horizon. IRI is one number, so it does not give the real shape of the surface: the waves are illustrative, with a size that grows with IRI. "
             "The titles use the condition colours of the FHWA scale. The materials of the layers are not inputs, so the textures only show the type of layer.")

LEARN_TITLE = "Learn: what makes a pavement rougher?"
LEARN_INTRO = ("Pick a factor on the left. Each lesson has three parts: (1) the engineering explanation, (2) what the LTPP data show (clear or unclear), "
               "(3) the limits. For time, traffic, initial IRI and the thickness of the asphalt and base layers you can also move a slider and watch the forecast of the model. "
               "For climate and the other factors there is no curve on purpose: the data mix them with the region, so a curve would teach the wrong lesson.")

def guide_blocks():
    """(tag, text) pairs for the Guide tab. The input descriptions come from FIELDS and HELP, so they always match the program."""
    out = [("h1", "User guide"),
           ("", "This program forecasts the International Roughness Index (IRI, m/km) of an asphalt pavement from its age, its latest IRI, "
                "traffic, climate and layer thicknesses. Two models run side by side: XGBoost (the main model, with an 80% prediction range) and an LSTM."),
           ("h2", "Quick start"),
           ("", "1. Check the boxes on the left (climate boxes start with example values for a hot Iraqi climate; edit them for your site).\n"
                "2. Choose 'I have a recent IRI measurement' or 'I don't have one'.\n"
                "3. Type the forecast horizon: the number of years after the age you entered.\n"
                "4. Press Predict (or Enter).\n"
                "5. Read the two predicted IRI values, their condition class, the curve with its shaded 80% range and the table by year.\n"
                "6. Optional: SHAP explanation shows what pushed the forecast up or down; Export CSV saves the table."),
           ("h2", "The input boxes")]
    for key, label, unit, _hint in FIELDS:
        out.append(("b", f"{label} ({unit})"))
        out.append(("", HELP.get(key, "")))
    out += [("b", "Forecast horizon (years)"), ("", HELP["horizon"]),
            ("b", "Previous visits (optional)"), ("", HELP["history"]),
            ("h2", "Reading the results"),
            ("", "XGBoost: " + HELP["xgb"] + " The condition class is shown under the number.\n"
                 "LSTM: " + HELP["lstm"] + "\n"
                 "The text note under the two numbers gives the expected accuracy of the model for that horizon from 5-fold cross-validation on unseen sections, "
                 "the 80% range, and any warnings.\n"
                 "The shaded band is an 80% prediction range (split conformal, from cross-validation on unseen sections). It widens with the horizon."),
           ("h2", "Warnings you may see"),
           ("", "Extrapolation / climate: if a climate value is outside the range of the LTPP training data, the program replaces it with the nearest edge of that range before "
                "running the models, because tree models cannot extrapolate. The forecast then does NOT include the effect of the part beyond the edge (for example the heat above about 35.4 C).\n"
                "Age note: few LTPP sections are older than about 11 years, so forecasts beyond that age are less reliable and the curve is flat.\n"
                "Hot-climate note: in the hot-climate hold-out test the model improved on 'no change' by only about 1%, so for hot sites treat the forecast as a rough trend."),
           ("h2", "Condition classes"),
           ("", SCALE_TEXT_INTL + "\nThe Forecast and Road view tabs use the FHWA scale, an international performance-measure standard for IRI (95 and 170 in/mi converted to m/km). "
                "The Prospective forecast tab, which works with measurements of an Iraqi road, uses the scale of the Roads and Bridges Directorate from the Iraqi road-survey report:\n" + SCALE_TEXT_IRAQ + "\n"
                "The two scales differ, so compare classes only with the same scale."),
           ("h2", "If there is no recent IRI measurement"),
           ("", HELP["mode_unknown"]),
           ("h2", "The Road view tab"),
           ("", "After Predict, this tab draws the road you entered: the layers with the thicknesses of the inputs to scale, and the surface profile now and after the forecast horizon, "
                "coloured by the condition class. The wavy surface is illustrative (IRI is one number, so it does not give the real shape of the surface); its size grows with IRI."),
           ("h2", "The Learn tab"),
           ("", "For students and for anyone who wants to understand the factors. Pick a factor (traffic, layer thickness, climate...) and read three things: "
                "the engineering explanation, what the LTPP data show (marked clear or unclear) and the limits of that result. "
                "For time, traffic, initial IRI and the layer thicknesses, move the slider: the curve shows how the XGBoost forecast changes when only that factor changes. For climate there is no curve on purpose, because LTPP climate is mixed with the region. "
                "It shows what the model learned from LTPP; it is not proof of cause, and it cannot show values outside the LTPP training range.\n"
                "If the study files (effects_evidence.csv, shap_dependence_bands.csv, additive_curve_agreement.csv, within_section_effects.csv, growth_by_age_traffic.csv, cycle_slopes.csv) "
                "are in the program folder, every lesson also shows the stability study: whether the direction of the effect survives resampling of whole sections "
                "(Clear, Conditional or Unclear), whether a model without interactions finds the same shape, and what is found when a section is compared with itself. "
                "The button 'Show stability curve' draws the effect with its resampling band."),
           ("h2", "The buttons"),
           ("", "Predict: " + HELP["predict"] + "\nSHAP explanation: " + HELP["shap"] + "\nExport CSV: " + HELP["export"] +
                "\nReset: " + HELP["reset"] + "\nAbout: " + HELP["about"] +
                "\nThe Prospective forecast tab has its own three buttons (see that tab)."),
           ("h2", "Limits"),
           ("", "The models were trained on LTPP (US and Canada) data only and have not been validated on Iraqi roads. "
                "In section-wise cross-validation XGBoost was more accurate than the LSTM at every horizon. "
                "Accuracy is lower for hot climates and for ages beyond the LTPP data. "
                "The program is a decision aid; it does not replace measurement."),
           ("h2", "Files the program uses"),
           ("", "app_models_v2 (folder with the trained models) and Iraq_calibration_data.xlsx (for the Prospective forecast tab) must be in the same folder as the program.")]
    return out


# ------------------------------------------------- factor study (optional files next to the program)
STUDY_FILES = ("effects_evidence.csv", "shap_dependence_bands.csv", "additive_curve_agreement.csv",
               "within_section_effects.csv", "growth_by_age_traffic.csv", "cycle_slopes.csv")
STUDY_KEY = {"time": "dt"}          # lesson key -> factor name used by the study scripts

def load_factor_study():
    """Read the output of shap_dependence_bootstrap.py, classify_effects.py, additive_model_check.py and within_section_analysis.py.
    Every file is optional; a missing file only removes the matching lines of the Learn tab."""
    out = {}
    for f in STUDY_FILES:
        for d in (app_dir(), os.path.join(app_dir(), "factor_study")):
            p = os.path.join(d, f)
            if os.path.exists(p):
                try:
                    out[f] = pd.read_csv(p)
                except Exception:
                    pass
                break
    return out

def study_lines(study, key):
    """list of (tag, text) lines for one lesson, built only from the study files that exist"""
    fk = STUDY_KEY.get(key, key); out = []
    ev = study.get("effects_evidence.csv")
    if ev is not None and (ev.factor == fk).any():
        r = ev[ev.factor == fk].iloc[0]
        tag = {"Clear": "clear", "Conditional": "cond", "Unclear": "unclear"}.get(str(r.evidence), "h")
        out.append(("h", "Stability study (resampling of whole sections, 30 refits): "))
        out.append((tag, str(r.evidence)))
        out.append(("", f". The effect is {r.direction} in {r.direction_stability_pct:.0f}% of the refits; the 5-95% band excludes zero in "
                        f"{r.band_coverage_pct:.0f}% of the bins; {r.monotonicity_pct:.0f}% of the steps follow the main direction. "
                        f"Size of the effect over the LTPP range: {r.effect_range_m_per_km:.2f} m/km.\n"))
        if isinstance(r.note, str) and r.note.strip():
            out.append(("", "Note: " + r.note.strip() + "\n"))
    ad = study.get("additive_curve_agreement.csv")
    if ad is not None and (ad.factor == fk).any():
        r = ad[ad.factor == fk].iloc[0]; c = float(r.correlation)
        how = ("the same shape is found by a model without interactions, so the effect does not depend on other factors" if c >= 0.9 else
               "the shape is similar in a model without interactions" if c >= 0.75 else
               "a model without interactions does not reproduce the shape: the effect depends on the other factors and should not be read alone")
        out.append(("h", "Check with an additive model: ")); out.append(("", f"correlation {c:.2f}; {how}.\n"))
    we = study.get("within_section_effects.csv"); cs = study.get("cycle_slopes.csv"); gr = study.get("growth_by_age_traffic.csv")
    if key == "time" and we is not None:
        w = we[(we.model == "within") & we.term.str.startswith("age")]
        p = we[(we.model == "pooled") & we.term.str.startswith("age")]
        if len(w) and len(p):
            w, p = w.iloc[0], p.iloc[0]
            txt = (f"Same pavement cycle compared with itself: IRI rises {w.estimate:.3f} m/km per year of age "
                   f"(95% range {w.ci_low:.3f} to {w.ci_high:.3f}); comparing different sections gives {p.estimate:.3f}. ")
            if cs is not None and len(cs):
                txt += f"{100 * float((cs.slope > 0).mean()):.0f}% of the {len(cs)} pavement cycles have a rising IRI.\n"
            out.append(("h", "Within the same section: ")); out.append(("", txt))
    if key == "kesal" and we is not None:
        w = we[(we.model == "within") & we.term.str.contains("ESAL")]
        p = we[(we.model == "pooled") & we.term.str.contains("ESAL")]
        if len(w) and len(p):
            w, p = w.iloc[0], p.iloc[0]
            txt = (f"Cumulative ESAL within the same pavement cycle: {w.estimate:.3f} m/km per million ESAL "
                   f"(95% range {w.ci_low:.3f} to {w.ci_high:.3f}); between sections the estimate is {p.estimate:.3f} "
                   f"(range {p.ci_low:.3f} to {p.ci_high:.3f}). Age and cumulative ESAL move together inside a cycle "
                   f"(correlation {float(w.within_corr_age_esal):.2f}), so their effects cannot be fully separated. ")
            if gr is not None and (gr.grouping == "traffic").any():
                g = gr[gr.grouping == "traffic"].set_index("level")
                if {"low", "medium", "high"} <= set(g.index):
                    txt += (f"Growth between consecutive visits by annual-ESAL tercile: low {g.loc['low', 'growth_m_per_km_per_year']:.3f}, "
                            f"medium {g.loc['medium', 'growth_m_per_km_per_year']:.3f}, high {g.loc['high', 'growth_m_per_km_per_year']:.3f} m/km per year")
                    lo_, me_, hi_ = (float(g.loc[k, "growth_m_per_km_per_year"]) for k in ("low", "medium", "high"))
                    txt += (" (growth rises steadily with traffic)." if lo_ < me_ < hi_ else " (no steady increase from low to high traffic).")
            out.append(("h", "Within the same section: ")); out.append(("", txt + "\n"))
    return out
