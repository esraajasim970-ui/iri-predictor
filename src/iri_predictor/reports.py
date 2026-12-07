"""One-page PDF and Word reports."""
from .config import APP_VERSION, AUTHOR, DEPT, UNIV
from .content import NICE, SHAP_BETWEEN, SHAP_GREY

# ------------------------------------------------- one-page report of a forecast (PDF always, Word if python-docx is installed)
def shap_sentences(sv, h, known=True):
    """Plain-language reading of the SHAP bars (sv: Series of contributions, m/km)."""
    if sv is None or len(sv) == 0:
        return ""
    top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(3)
    parts = []
    for k, v in top.items():
        nm = NICE.get(k, k)
        parts.append(f"{nm} {'raises' if v > 0 else 'lowers'} the forecast by {abs(v):.2f} m/km")
    what = "change in IRI" if known else "IRI level"
    txt = (f"The three inputs with the largest influence on the predicted {what} at +{h:g} years: " + "; ".join(parts) + ". ")
    if any(k in SHAP_GREY for k in top.index):
        txt += ("Climate bars show what the model learned from LTPP data, where climate is mixed with region, soil and maintenance practice; "
                "they are not a proven effect of temperature or rain. ")
    if any(SHAP_BETWEEN.get(k, 0) >= 0.85 for k in top.index):
        txt += ("Inputs with a high between-section share (climate, layer thicknesses) mostly distinguish one road from another, not how a road deteriorates over time. ")
    return txt + "The bars explain the model; they do not prove a cause."

def _report_curve(ax, R):
    c = R["curve"]
    ax.plot(c["age"], c["XGBoost"], color="#1f6f3f", label="XGBoost")
    if c.get("hw") is not None:
        ax.fill_between(c["age"], c["XGBoost"] - c["hw"], c["XGBoost"] + c["hw"], color="#1f6f3f", alpha=.12, label="XGBoost 80% range")
    if R["known"] and c.get("LSTM") is not None:
        ax.plot(c["age"], c["LSTM"], color="#2b5fa8", label="LSTM")
    ax.scatter([R["age"]], [R["iri_now"]], color="k", zorder=5, label="latest measured" if R["known"] else "estimated present")
    ax.axvline(R["age"] + R["h"], color="gray", ls=":")
    ax.set_xlabel("Pavement age (years)", fontsize=7); ax.set_ylabel("IRI (m/km)", fontsize=7)
    ax.set_title("IRI forecast", fontsize=8); ax.grid(alpha=.3); ax.tick_params(labelsize=7); ax.legend(fontsize=6)

def _report_shap(ax, R):
    sv = R["sv"].reindex(R["sv"].abs().sort_values().index)
    cols = ["#b5b5b5" if k in SHAP_GREY else ("#c0392b" if v > 0 else "#2471a3") for k, v in zip(sv.index, sv.values)]
    ax.barh([NICE.get(k, k) + (" *" if k in SHAP_GREY else "") for k in sv.index], sv.values, color=cols)
    ax.axvline(0, color="k", lw=.8); ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Contribution to the forecast (m/km)", fontsize=7); ax.set_title("Why this forecast? (SHAP)", fontsize=8)

def write_report_pdf(fn, R):
    """One A4 page. R: dict built by the program (inputs, results, curve, SHAP, explanation)."""
    import textwrap
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8.27, 11.69), dpi=100)
    fig.text(0.06, 0.968, "IRI forecast report", fontsize=17, fontweight="bold", color="#17375e")
    fig.text(0.06, 0.948, f"{AUTHOR}  |  {DEPT}  |  {UNIV}  |  IRI Predictor {APP_VERSION}  |  {R['date']}", fontsize=7.5, color="#444")
    if R.get("title"):
        fig.text(0.06, 0.930, R["title"], fontsize=9.5, fontstyle="italic")
    a = fig.add_axes([0.06, 0.665, 0.42, 0.235]); a.axis("off")
    a.set_title("Inputs", loc="left", fontsize=9, fontweight="bold")
    t = a.table(cellText=[[k, v] for k, v in R["inputs"]], colWidths=[0.52, 0.48], bbox=[0, 0, 1, 0.94], cellLoc="left")
    t.auto_set_font_size(False); t.set_fontsize(7)
    b = fig.add_axes([0.52, 0.66, 0.42, 0.235]); b.axis("off")
    b.set_title("Result", loc="left", fontsize=9, fontweight="bold")
    b.text(0.0, 0.80, f"{R['xgb']:.2f}", fontsize=26, fontweight="bold", color="#1f6f3f", transform=b.transAxes)
    b.text(0.36, 0.86, "m/km  XGBoost (main model)", fontsize=8, transform=b.transAxes)
    b.text(0.36, 0.77, R["xgb_class"], fontsize=11, fontweight="bold", color=R["xgb_color"], transform=b.transAxes)
    b.text(0.0, 0.60, "\n".join(l2 for l in R["result_lines"] for l2 in textwrap.wrap(l, 62)), fontsize=7.6, va="top", transform=b.transAxes, linespacing=1.5)
    c = fig.add_axes([0.06, 0.560, 0.88, 0.085]); c.axis("off")
    nc = len(R["year_head"])
    tt = c.table(cellText=R["year_rows"], colLabels=R["year_head"], colWidths=[0.2] + [0.8 / (nc - 1)] * (nc - 1), bbox=[0, 0, 1, 1], cellLoc="center")
    tt.auto_set_font_size(False); tt.set_fontsize(7)
    _report_curve(fig.add_axes([0.09, 0.33, 0.40, 0.21]), R)
    _report_shap(fig.add_axes([0.70, 0.33, 0.26, 0.21]), R)
    fig.text(0.06, 0.285, "Explanation", fontsize=9, fontweight="bold")
    lines = []
    for para in R["explain"].split("\n"):
        lines += textwrap.wrap(para, 128) or [""]
    if len(lines) > 30:
        lines = lines[:29] + ["... (see the program window for the full note)"]
    fig.text(0.06, 0.272, "\n".join(lines), fontsize=7.2, va="top", linespacing=1.35)
    fig.text(0.06, 0.02, "Forecast by a model trained on LTPP data (US/Canada); treat the result as decision support, not as a measurement. "
             "In the SHAP chart, grey bars marked with * are climate inputs (temperature, rain, humidity); red bars raise the forecast and blue bars lower it.", fontsize=6.5, color="#666")
    fig.savefig(fn, format="pdf")
    return fn

def write_report_docx(fn, R):
    """Word version (needs python-docx; raises ImportError if it is not installed)."""
    import io
    from docx import Document
    from docx.shared import Pt, Cm, Inches
    from matplotlib.figure import Figure
    d = Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(1.6); s.top_margin = s.bottom_margin = Cm(1.4)
    st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(9)
    d.add_heading("IRI forecast report", level=1)
    d.add_paragraph(f"{AUTHOR}  |  {DEPT}  |  {UNIV}  |  IRI Predictor {APP_VERSION}  |  {R['date']}")
    if R.get("title"):
        d.add_paragraph(R["title"])
    d.add_heading("Inputs", level=2)
    tb = d.add_table(rows=0, cols=4); tb.style = "Table Grid"
    half = (len(R["inputs"]) + 1) // 2
    for i in range(half):
        cells = tb.add_row().cells
        for j, idx in enumerate((i, i + half)):
            if idx < len(R["inputs"]):
                cells[2 * j].text, cells[2 * j + 1].text = R["inputs"][idx]
    d.add_heading("Result", level=2)
    d.add_paragraph(f"XGBoost (main model): {R['xgb']:.2f} m/km - {R['xgb_class']}")
    for ln in R["result_lines"]:
        d.add_paragraph(ln)
    t2 = d.add_table(rows=1, cols=len(R["year_head"])); t2.style = "Table Grid"
    for i, h_ in enumerate(R["year_head"]): t2.rows[0].cells[i].text = h_
    for r in R["year_rows"]:
        cells = t2.add_row().cells
        for i, v in enumerate(r): cells[i].text = v
    imgs = []
    for fnc, w in ((_report_curve, 6.2), (_report_shap, 5.2)):
        f = Figure(figsize=(w, 3.0), dpi=150); fnc(f.add_subplot(111), R); f.tight_layout()
        bio = io.BytesIO(); f.savefig(bio, format="png"); bio.seek(0); imgs.append((bio, w))
    pt = d.add_table(rows=1, cols=2)
    for cell, (bio, w) in zip(pt.rows[0].cells, imgs):
        cell.paragraphs[0].add_run().add_picture(bio, width=Inches(3.3))
    d.add_heading("Explanation", level=2)
    for para in R["explain"].split("\n"):
        if para.strip():
            d.add_paragraph(para)
    p = d.add_paragraph("Forecast by a model trained on LTPP data (US/Canada); treat the result as decision support, not as a measurement. In the SHAP chart, grey bars marked with * are climate inputs (temperature, rain, humidity); red bars raise the forecast and blue bars lower it.")
    p.runs[0].font.size = Pt(7.5)
    d.save(fn)
    return fn
