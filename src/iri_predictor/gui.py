"""Tkinter user interface."""
import os
import sys
import json
import csv
import numpy as np
import pandas as pd
from .config import APP_VERSION, AUDIENCE, AUTHOR, DEPT, FIELDS, HELP, HIGH_IRI, HMIN, IRAQ_FILE, IRI_NOW, OPTIONAL, PRESET_FILE, SCALE_TEXT_INTL, SCALE_TEXT_IRAQ, SITE_DEFAULTS, SUPERVISOR, UNIV
from .core import default_dir, CLIMATE_KEYS, app_dir, classify_iri, clip_climate, fmt_range, horizon_class, parse_inputs, range_warnings, to_float
from .model import Predictor
from .batch import batch_forecast, compare_with_frozen, frozen_at_date, load_climate_presets, load_iraq_rows, prospective_forecast, summarize_comparison, write_batch_template, write_preset_template
from .calibration import build_local_pairs, local_calibration, local_data_report, save_local_calibration
from .content import CURVE_KEYS, INSTRUCTION_TEXT, LEARN_BASE_NOTE, LEARN_INTRO, LEARN_TITLE, LESSONS, NICE, NOCURVE_TEXT, PROSPECTIVE_INTRO, ROAD_NOTE, SHAP_BETWEEN, SHAP_GREY, SHAP_STABILITY, STUDY_KEY, VALIDITY_NOTE, VALIDITY_ROWS, between_label, guide_blocks, load_factor_study, study_lines
from .reports import shap_sentences, write_report_docx, write_report_pdf
from .road3d import draw_road3d
from .learn import learn_range, whatif_base, whatif_curve

def run_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    class Tip:
        """small yellow help box that appears when the mouse rests on a widget"""
        def __init__(self, widget, text, delay=350):
            self.w, self.text, self.delay, self.tw, self.job = widget, text, delay, None, None
            widget.bind("<Enter>", self._enter, add="+"); widget.bind("<Leave>", self._leave, add="+")
            widget.bind("<ButtonPress>", self._leave, add="+")
        def _enter(self, _e=None):
            self._cancel(); self.job = self.w.after(self.delay, self._show)
        def _cancel(self):
            if self.job:
                self.w.after_cancel(self.job); self.job = None
        def _leave(self, _e=None):
            self._cancel()
            if self.tw:
                self.tw.destroy(); self.tw = None
        def _show(self):
            if self.tw or not self.text:
                return
            x, y = self.w.winfo_rootx() + 24, self.w.winfo_rooty() + self.w.winfo_height() + 4
            self.tw = tw = tk.Toplevel(self.w); tw.wm_overrideredirect(True)
            _txt = self.text
            tk.Label(tw, text=_txt, justify="left", background="#fffde7", relief="solid", borderwidth=1,
                     wraplength=340, font=("Segoe UI", 9), padx=6, pady=4).pack()
            tw.update_idletasks()
            if x + tw.winfo_width() > tw.winfo_screenwidth() - 8:
                x = tw.winfo_screenwidth() - tw.winfo_width() - 8
            if y + tw.winfo_height() > tw.winfo_screenheight() - 40:
                y = self.w.winfo_rooty() - tw.winfo_height() - 4
            tw.wm_geometry(f"+{max(0, x)}+{max(0, y)}")

    try:                                                             # own taskbar identity, so Windows shows this icon and not python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MustansiriyahUniv.IRIPredictor.v9")
    except Exception:
        pass
    root = tk.Tk()
    root.title("IRI Predictor - Esraa Jasim Segar")
    for _d in (getattr(sys, "_MEIPASS", None), app_dir(), os.path.dirname(sys.executable), os.path.dirname(os.path.abspath(__file__))):
        _ico = os.path.join(_d, "app_icon.ico") if _d else None
        if _ico and os.path.exists(_ico):
            try:
                root.iconbitmap(default=_ico)                        # window and taskbar icon (all windows)
            except Exception:
                pass
            try:                                                     # PNG copy of the icon as a second route for the taskbar
                _png = os.path.join(_d, "app_icon.png")
                if os.path.exists(_png):
                    _img = tk.PhotoImage(file=_png); root.iconphoto(True, _img); root._icon_ref = _img
            except Exception:
                pass
            break
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()      # fit the window to small laptop screens
    ww, wh = min(1180, sw - 20), min(760, sh - 80)
    root.geometry(f"{ww}x{wh}+{max(0, (sw - ww) // 2)}+0"); root.minsize(min(1000, ww), min(560, wh))
    try:
        root.state("zoomed")                                         # use the whole screen so the curve and the table are not cut
    except Exception:
        pass
    style = ttk.Style(); style.theme_use("clam")
    NAVY = "#17375e"
    style.configure("Head.TLabel", background=NAVY, foreground="white")
    style.configure("Big.TLabel", font=("Segoe UI", 20, "bold"))
    style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

    # ---- header
    head = tk.Frame(root, bg=NAVY); head.pack(fill="x")
    ttk.Label(head, text="Pavement Roughness (IRI) Predictor", style="Head.TLabel",
              font=("Segoe UI", 17, "bold")).pack(pady=(10, 0))
    ttk.Label(head, text="XGBoost + LSTM models trained on LTPP data", style="Head.TLabel",
              font=("Segoe UI", 10)).pack()
    ttk.Label(head, text=f"{AUTHOR}  |  {DEPT}  |  {UNIV}  |  {SUPERVISOR}", style="Head.TLabel",
              font=("Segoe UI", 9)).pack(pady=(2, 0))
    ttk.Label(head, text=AUDIENCE, style="Head.TLabel", font=("Segoe UI", 9, "italic")).pack(pady=(0, 8))

    # ---- load models
    folder = os.path.join(app_dir(), "models" if os.path.isdir(os.path.join(app_dir(), "models")) else "app_models_v2")                        # v2 models (1,245 sections), preferred
    if not os.path.exists(os.path.join(folder, "model_config.json")):
        folder = os.path.join(app_dir(), "outputs_monotone")                 # older constrained models (109 sections)
    if not os.path.exists(os.path.join(folder, "model_config.json")):
        folder = os.path.join(app_dir(), "outputs")                          # old models (kept untouched)
    if not os.path.exists(os.path.join(folder, "model_config.json")):       # models bundled inside the exe
        bundled = os.path.join(getattr(sys, "_MEIPASS", app_dir()), "outputs")
        if os.path.exists(os.path.join(bundled, "model_config.json")):
            folder = bundled
    if not os.path.exists(os.path.join(folder, "model_config.json")):
        if os.path.exists(os.path.join(app_dir(), "model_config.json")):
            folder = app_dir()
        else:
            messagebox.showinfo("Models folder", "Select the folder that contains xgb_iri.json, lstm_iri.pt, "
                                                 "lstm_scaler.pkl and model_config.json")
            folder = filedialog.askdirectory(title="Select the 'outputs' folder")
    try:
        P = Predictor(folder)
    except Exception as e:
        try:
            import traceback
            with open(os.path.join(app_dir(), "error_log.txt"), "w", encoding="utf-8") as _f:
                _f.write(traceback.format_exc())                      # full error text, so a failure in the packaged exe can be diagnosed
        except Exception:
            pass
        messagebox.showerror("Cannot load the models", f"{type(e).__name__}: {e}\n\n(details saved in error_log.txt next to the program)")
        root.destroy(); return

    nb = ttk.Notebook(root); nb.pack(fill="both", expand=True)
    tab_fc = ttk.Frame(nb); tab_rv = ttk.Frame(nb, padding=8); tab_ln = ttk.Frame(nb, padding=8); tab_pr = ttk.Frame(nb, padding=14); tab_gd = ttk.Frame(nb, padding=6)
    nb.add(tab_fc, text="  Forecast  "); nb.add(tab_rv, text="  Road view  "); nb.add(tab_ln, text="  Learn  "); nb.add(tab_pr, text="  Prospective forecast  "); nb.add(tab_gd, text="  Guide  ")
    body = ttk.Frame(tab_fc, padding=10); body.pack(fill="both", expand=True)
    left = ttk.Frame(body); left.pack(side="left", fill="y")
    right = ttk.Frame(body); right.pack(side="left", fill="both", expand=True, padx=(10, 0))

    def section(parent, title):
        """panel with a navy title bar (like the Learn/Guide headings); returns the inner frame for the widgets"""
        outer = tk.Frame(parent, bd=1, relief="solid", highlightthickness=0)
        tk.Label(outer, text=title, bg=NAVY, fg="white", font=("Segoe UI", 10, "bold"), pady=3).pack(fill="x")
        inner = ttk.Frame(outer, padding=8); inner.pack(fill="both", expand=True)
        return outer, inner

    cols = ttk.Frame(left); cols.pack(side="top", fill="x", anchor="n")
    col1 = ttk.Frame(cols); col1.pack(side="left", fill="y", anchor="n")
    col2 = ttk.Frame(cols); col2.pack(side="left", fill="y", anchor="n", padx=(8, 0))
    io, ii = section(left, "Instruction"); io.pack(side="top", fill="x", pady=(2, 0))
    ttk.Label(ii, text=INSTRUCTION_TEXT, justify="left", wraplength=640, font=("Segoe UI", 9)).pack(anchor="w")

    mode = tk.StringVar(value="known")
    mo, mf = section(col1, f"{IRI_NOW}"); mo.pack(fill="x", pady=(0, 6))
    rb1 = ttk.Radiobutton(mf, text="I have a recent IRI measurement", variable=mode, value="known"); rb1.pack(anchor="w")
    rb2 = ttk.Radiobutton(mf, text="I don't have one (estimate it + the future)", variable=mode, value="unknown"); rb2.pack(anchor="w")

    GROUPS = [("Basic parameters", col1, ("age", "iri", "iri0", "esal", "kesal")),
              ("Pavement structure", col1, ("ac", "base", "sub")),
              ("Climate parameters", col2, ("mat", "t_hot", "precip", "hum"))]
    FD = {f[0]: f for f in FIELDS}
    entries = {}
    age_lab = None
    for title, parent, keys in GROUPS:
        so, si = section(parent, title); so.pack(fill="x", pady=(0, 6))
        for r, key in enumerate(keys):
            _k, label, unit, hint = FD[key]
            lw = ttk.Label(si, text=label, wraplength=150, justify="left"); lw.grid(row=r, column=0, sticky="w", pady=2)
            if key == "age":
                age_lab = lw
            e = ttk.Entry(si, width=9, justify="right"); e.grid(row=r, column=1, padx=6, pady=2)
            uw = ttk.Label(si, text=unit, foreground="#555"); uw.grid(row=r, column=2, sticky="w")
            entries[key] = e
            htxt = HELP.get(key, "")
            if key in P.ranges:
                lo_, _med, hi_ = P.ranges[key]
                htxt += f"\nRange in the training data: {fmt_range(lo_)} to {fmt_range(hi_)}."
            for wd in (lw, e, uw):
                Tip(wd, htxt)
    # ---- climate presets: choose a city to fill the climate boxes from iraq_climate_presets.csv
    preset_path = os.path.join(app_dir(), PRESET_FILE)
    try:
        write_preset_template(preset_path)
    except Exception:
        pass
    try:
        PRESETS = load_climate_presets(preset_path)
    except Exception:
        PRESETS = {}
    clim_in = entries["mat"].master
    city_l = ttk.Label(clim_in, text="City preset", wraplength=150, justify="left"); city_l.grid(row=4, column=0, sticky="w", pady=(6, 2))
    city_cb = ttk.Combobox(clim_in, width=17, state="readonly", values=list(PRESETS) if PRESETS else ["(file has no complete rows)"])
    city_cb.grid(row=4, column=1, columnspan=2, padx=6, pady=(6, 2), sticky="w")
    def apply_city(_e=None):
        p_ = PRESETS.get(city_cb.get())
        if not p_:
            return
        for k_ in CLIMATE_KEYS:
            entries[k_].delete(0, "end")
            if p_.get(k_) is not None:
                entries[k_].insert(0, f"{p_[k_]:g}")
    city_cb.bind("<<ComboboxSelected>>", apply_city)
    for wd in (city_l, city_cb):
        Tip(wd, HELP["city"])
    ho, hi_f = section(col2, "Forecast"); ho.pack(fill="x", pady=(0, 6))
    hl = ttk.Label(hi_f, text="Forecast horizon", font=("Segoe UI", 10, "bold")); hl.grid(row=0, column=0, sticky="w")
    e_h = ttk.Entry(hi_f, width=9, justify="right"); e_h.grid(row=0, column=1, padx=6)
    hu = ttk.Label(hi_f, text="years", foreground="#555"); hu.grid(row=0, column=2, sticky="w")
    for wd in (hl, e_h, hu):
        Tip(wd, HELP["horizon"])
    ttk.Label(hi_f, text=f"between {HMIN:g} and {P.HMAX:g}", foreground="#777", font=("Segoe UI", 8)).grid(
        row=1, column=1, columnspan=2, sticky="w", padx=6)
    floor_var = tk.BooleanVar(value=True)
    cb_floor = ttk.Checkbutton(hi_f, text="Do not show a value below the latest measurement", variable=floor_var)
    cb_floor.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
    Tip(cb_floor, "Without maintenance, roughness does not fall. The models can give a value a little below the latest "
                  "measurement because LTPP measurements are noisy (about one third of one-year changes are negative). "
                  "When ticked, any such value is shown as the latest measurement. The model itself is not changed, "
                  "and Export CSV keeps both the raw and the shown values.")
    vo, vi = section(col2, "Previous visits (optional, for LSTM)"); vo.pack(fill="x", pady=(0, 6))
    hist_l = ttk.Label(vi, text="one per line, oldest first:\nage, IRI, ESAL (million)", foreground="#555", font=("Segoe UI", 8))
    hist_l.pack(anchor="w")
    t_hist = tk.Text(vi, width=26, height=4, font=("Consolas", 9)); t_hist.pack(pady=2)
    Tip(hist_l, HELP["history"]); Tip(t_hist, HELP["history"])
    Tip(rb1, HELP["mode_known"]); Tip(rb2, HELP["mode_unknown"])

    def set_defaults():
        entries["iri"].config(state="normal"); t_hist.config(state="normal")
        for key, e in entries.items():
            e.delete(0, "end")
            if key in SITE_DEFAULTS:
                e.insert(0, f"{SITE_DEFAULTS[key]:g}")
            elif key in P.ranges and key not in OPTIONAL:
                e.insert(0, f"{P.ranges[key][1]:.3g}")
        e_h.delete(0, "end"); e_h.insert(0, "5")
        t_hist.delete("1.0", "end")
        try: mode.set("known")
        except NameError: pass
        auto["on"] = True; refresh_esal()

    # cumulative ESAL = annual ESAL x age, shown live; typing a number in the box overrides it
    auto = {"on": True}
    def refresh_esal(*_):
        if not auto["on"]:
            return
        try:
            a, k = to_float(entries["age"].get()), to_float(entries["kesal"].get())
        except ValueError:
            return
        e = entries["esal"]; e.delete(0, "end")
        if a is not None and k is not None:
            e.insert(0, f"{k * a / 1000.0:.4g}")
    def esal_typed(_ev=None):
        auto["on"] = entries["esal"].get().strip() == ""
        refresh_esal()
    entries["age"].bind("<KeyRelease>", refresh_esal)
    entries["kesal"].bind("<KeyRelease>", refresh_esal)
    entries["esal"].bind("<KeyRelease>", esal_typed)
    set_defaults()

    def on_mode(*_):
        if age_lab is not None:
            age_lab.config(text="Pavement age (today)" if mode.get() == "unknown" else FIELDS[0][1])
        if mode.get() == "unknown":
            entries["iri"].delete(0, "end"); entries["iri"].config(state="disabled")
            t_hist.delete("1.0", "end"); t_hist.config(state="disabled")
        else:
            entries["iri"].config(state="normal"); t_hist.config(state="normal")
            if not entries["iri"].get() and "iri" in P.ranges: entries["iri"].insert(0, f"{P.ranges['iri'][1]:.3g}")
            if not entries["iri0"].get() and "iri0" in P.ranges: entries["iri0"].insert(0, f"{P.ranges['iri0'][1]:.3g}")
    mode.trace_add("write", on_mode)
    if P.A is None:
        for w in mf.winfo_children()[1:]: w.config(state="disabled")

    # ---- results area
    top = ttk.Frame(right); top.pack(fill="x")
    labs = []; cls_labs = []
    for c, (title, color) in enumerate((("XGBoost (main model)", "#1f6f3f"), ("LSTM", "#2b5fa8"))):
        f = ttk.LabelFrame(top, text=f" {title} ", padding=8); f.grid(row=0, column=c, sticky="ew", padx=(0, 8))
        Tip(f, HELP["xgb"] if c == 0 else HELP["lstm"])
        top.columnconfigure(c, weight=1)
        lab = ttk.Label(f, text="-", style="Big.TLabel", foreground=color); lab.pack()
        ttk.Label(f, text="predicted IRI (m/km)", foreground="#666", font=("Segoe UI", 8)).pack()
        cl = ttk.Label(f, text="", font=("Segoe UI", 11, "bold")); cl.pack()
        labs.append(lab); cls_labs.append(cl)
    lab_x, lab_l = labs
    cls_x, cls_l = cls_labs
    class StatusBox:
        """note under the results: fixed height with a scroll bar, so a long note does not squeeze the curve"""
        def __init__(self, parent):
            self.fr = ttk.Frame(parent); self.fr.pack(fill="x", pady=(6, 2))
            self.t = tk.Text(self.fr, height=3, wrap="word", font=("Segoe UI", 9), relief="flat", bg=root.cget("bg"), borderwidth=0, highlightthickness=0)
            self.sb = ttk.Scrollbar(self.fr, command=self.t.yview); self.t.config(yscrollcommand=self.sb.set)
            self.sb.pack(side="right", fill="y"); self.t.pack(side="left", fill="x", expand=True)
        def config(self, text=None, foreground=None, **kw):
            self.t.config(state="normal")
            if text is not None:
                self.t.delete("1.0", "end"); self.t.insert("1.0", text)
            if foreground is not None:
                self.t.config(fg=foreground)
            self.t.config(state="disabled")
    status = StatusBox(right)
    status.config(text="Enter the pavement data, then press Predict.")
    ttk.Label(right, text=SCALE_TEXT_INTL, foreground="#555", font=("Segoe UI", 8)).pack(fill="x")

    fig = Figure(figsize=(7.2, 3.6), dpi=100); ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=right); canvas.get_tk_widget().pack(fill="both", expand=True)
    def _refit(_e=None):                       # re-fit the labels to the real size of the canvas, so the title and axis labels are never cut
        try:
            fig.tight_layout(); canvas.draw_idle()
        except Exception:
            pass
    canvas.get_tk_widget().bind("<Configure>", _refit, add="+")      # add="+" keeps matplotlib's own resize handler, so the figure always fits the frame
    nyr = int(P.HMAX)
    tree = ttk.Treeview(right, columns=["model"] + [f"y{i}" for i in range(1, nyr + 1)] + ["yh"], show="headings", height=3)
    tree.heading("model", text="IRI after (years)"); tree.column("model", anchor="w", width=120, stretch=False)
    for i in range(1, nyr + 1):
        tree.heading(f"y{i}", text=str(i)); tree.column(f"y{i}", anchor="center", width=56, stretch=True)
    tree.heading("yh", text=""); tree.column("yh", anchor="center", width=70, stretch=True)
    tree["displaycolumns"] = ["model"]
    tree.pack(side="bottom", fill="x", pady=(6, 0), before=canvas.get_tk_widget())   # reserve room for both rows

    state = {}

    def predict():
        raw = {k: e.get() for k, e in entries.items()}
        raw["horizon"] = e_h.get(); raw["history"] = t_hist.get("1.0", "end")
        known = mode.get() == "known"
        cur, hist, h, errs = parse_inputs(raw, P.HMAX, P.K, known_iri=known)
        if errs:
            messagebox.showwarning("Please check the inputs", "\n".join(errs)); return
        warns = range_warnings({k: v for k, v in cur.items() if known or k not in ("iri",)}, P.ranges)
        cur_user = dict(cur)
        cur, clipped = clip_climate(cur, P.ranges)          # what the models actually see
        curve = np.linspace(HMIN, h, 40)                      # curve and table stop at the chosen horizon
        dts_all = np.concatenate([[h], curve, np.arange(1, int(P.HMAX) + 1)])
        with_iri0 = (not known) and cur.get("iri0") is not None
        try:
            if known:
                out = P.predict(cur, hist, dts=dts_all)
            else:
                out = P.predict_level(cur, dts_all, with_iri0)
                now = float(P.predict_level(cur, [0.0], with_iri0).XGBoost.iloc[0])
                cur["iri_est"] = now
        except Exception as e:
            messagebox.showerror("Prediction failed", f"{type(e).__name__}: {e}"); return
        floored = False
        out["XGBoost_raw"] = out["XGBoost"]; out["LSTM_raw"] = out["LSTM"] if "LSTM" in out else np.nan
        if known and floor_var.get():
            lo_ = float(cur["iri"])
            floored = bool((out["XGBoost"] < lo_).any() or (out["LSTM"] < lo_).any())
            out["XGBoost"] = out["XGBoost"].clip(lower=lo_); out["LSTM"] = out["LSTM"].clip(lower=lo_)
        pt, cv, yr = out.iloc[0], out.iloc[1:41], out.iloc[41:]
        hw = P.half_width(out.horizon_years.values) if known else None     # interval only for the main (known-IRI) model
        out["hw"] = hw if hw is not None else np.nan
        pt, cv, yr = out.iloc[0], out.iloc[1:41], out.iloc[41:]
        lab_x.config(text=f"{pt.XGBoost:.2f}"); lab_l.config(text=f"{pt.LSTM:.2f}" if known else "n/a")
        cx, cxc = classify_iri(float(pt.XGBoost)); cls_x.config(text=cx, foreground=cxc)
        if known:
            cl_, clc = classify_iri(float(pt.LSTM)); cls_l.config(text=cl_, foreground=clc)
        else:
            cls_l.config(text="")
        if known:
            msg = (f"Horizon = {h:g} years ({horizon_class(h)}).  {IRI_NOW} = {cur['iri']:.2f} m/km.  "
                   f"XGBoost change = {pt.XGBoost - cur['iri']:+.2f}, LSTM change = {pt.LSTM - cur['iri']:+.2f} m/km.")
        else:
            r2 = (P.A.get("cv_section_R2", {}) or {}).get("A_with_iri0" if with_iri0 else "A_no_IRI")
            msg = (f"ESTIMATED present IRI = {cur['iri_est']:.2f} m/km;  forecast at +{h:g} years ({horizon_class(h)}) = {pt.XGBoost:.2f} m/km.  "
                   f"Mode: {'age + traffic + climate + structure + initial IRI' if with_iri0 else 'no IRI information at all'}.")
            msg += f"\nLOW RELIABILITY: section-wise cross-validation R2 of this mode = {r2}. Treat as a rough trend, not a measurement." if r2 is not None else "\nLOW RELIABILITY: rough trend only."
        msg += f"\nCondition at +{h:g} years (XGBoost): {cx}."
        if known and P.cv_line(h):
            msg += "\n" + P.cv_line(h)
        if known and hw is not None:
            conf = int(round(100 * (1 - P.interval.get("alpha", 0.2))))
            msg += (f"\nXGBoost {conf}% range at +{h:g} years: {pt.XGBoost - pt.hw:.2f} to {pt.XGBoost + pt.hw:.2f} m/km "
                    f"(about {conf} of 100 similar sections were inside such a range in cross-validation).")
        if cur_user.get("t_hot") is not None and cur_user["t_hot"] > 27.8:
            msg += ("\nHOT-CLIMATE NOTE: in the hot-climate hold-out test (trained on sections cooler than 27.8 C, tested on hotter ones) "
                    "the model improved on 'no change' by only about 1%, so for hot sites treat the forecast as a rough trend.")
        if floored:
            msg += ("\nNOTE: the model gave a value slightly below the latest measurement for some years. Roughness does not fall without maintenance, "
                    "so those values are shown as the latest measurement (the difference is within the model error of about 0.3 m/km). "
                    "Untick the box under Forecast to see the raw model output.")
        if known and cur["iri"] > HIGH_IRI:
            msg += ("\nHIGH-IRI WARNING: a latest IRI above about 3.3 m/km is higher than 99% of all the LTPP measurements used for training (only about 1.7% are above 3). "
                    "Few examples exist in this range, so the models are less reliable here; treat the forecast with caution.")
        if (cur_user.get("age") or 0) + h > 11:
            msg += "\nAGE NOTE: few LTPP sections are older than about 11 years in this data, so the curve is flat and unreliable beyond that age."
        if warns:
            msg += "\nWARNING - extrapolation (less reliable): " + "; ".join(warns)
        if clipped:
            msg += ("\nThese climate inputs are outside the LTPP range, so the models used the nearest edge of the LTPP range instead (" + "; ".join(clipped) +
                    "), because tree models cannot extrapolate. The effect of the part beyond the edge is NOT in the forecast and could not be validated with LTPP data.")
        status.config(text=msg, foreground="#a15c00" if (warns or "HOT-CLIMATE NOTE" in msg or "AGE NOTE" in msg or "HIGH-IRI" in msg) else "black")
        try:
            road_update(cur, float(cur["iri"]) if known else float(cur["iri_est"]), float(pt.XGBoost), h, known)
        except Exception:
            pass                                          # the drawing must never stop a forecast
        ax.clear()
        ax.plot(cur["age"] + cv.horizon_years, cv.XGBoost, color="#1f6f3f", label="XGBoost")
        if known and hw is not None:
            ax.fill_between(cur["age"] + cv.horizon_years, cv.XGBoost - cv.hw, cv.XGBoost + cv.hw, color="#1f6f3f", alpha=.12,
                            label="XGBoost 80% range")
        if known:
            ax.plot(cur["age"] + cv.horizon_years, cv.LSTM, color="#2b5fa8", label="LSTM")
            ax.scatter([cur["age"]], [cur["iri"]], color="k", zorder=5, label="latest measured")
        else:
            ax.scatter([cur["age"]], [cur["iri_est"]], color="k", zorder=5, label="estimated present")
        ax.axvline(cur["age"] + h, color="gray", ls=":")
        ax.set(xlabel="Pavement age (years)", ylabel="IRI (m/km)", title="IRI forecast"); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); canvas.draw()
        tree.delete(*tree.get_children())
        nfull = int(np.floor(h + 1e-9))
        disp = ["model"] + [f"y{i}" for i in range(1, nfull + 1)] + (["yh"] if abs(h - nfull) > 1e-9 else [])
        tree["displaycolumns"] = disp
        tree.heading("yh", text=f"{h:g}")
        tree.insert("", "end", values=["XGBoost"] + [f"{v:.2f}" for v in yr.XGBoost] + [f"{pt.XGBoost:.2f}"])
        tree.insert("", "end", values=["LSTM"] + ([f"{v:.2f}" for v in yr.LSTM] if known else ["n/a"] * len(yr))
                    + [f"{pt.LSTM:.2f}" if known else "n/a"])
        tree.insert("", "end", values=["XGBoost condition"] + [classify_iri(float(v))[0] for v in yr.XGBoost] + [cx])
        state.update(msg=msg, cv=cv, cur=cur, cur_user=cur_user, hist=hist, h=h, known=known, with_iri0=with_iri0, table=pd.concat([out.iloc[:1], yr[yr.horizon_years <= h + 1e-9]]))

    def explain():
        if "cur" not in state:
            messagebox.showinfo("SHAP", "Press Predict first."); return
        try:
            if state.get("known", True):
                sv, base = P.shap_row(state["cur"], state["h"])
            else:
                sv, base = P.shap_level(state["cur"], state["h"], state["with_iri0"])
        except Exception as e:
            messagebox.showerror("SHAP failed", f"{type(e).__name__}: {e}"); return
        sv = sv.reindex(sv.abs().sort_values().index)
        win = tk.Toplevel(root); win.title("SHAP explanation - XGBoost")
        f2 = Figure(figsize=(8.6, 4.8), dpi=100); a2 = f2.add_subplot(111)
        cols = ["#b5b5b5" if k in SHAP_GREY else ("#c0392b" if v > 0 else "#2471a3") for k, v in zip(sv.index, sv.values)]
        a2.barh([NICE.get(k, k) + (" *" if k in SHAP_GREY else "") + between_label(k) for k in sv.index], sv.values, color=cols)
        a2.axvline(0, color="k", lw=.8)
        a2.set_xlabel("Contribution to predicted IRI " + ("change" if state.get("known", True) else "level") + " (m/km)")
        a2.set_title(f"Why this forecast?  (horizon = {state['h']:g} years)\n"
                     f"base {base:+.3f} + contributions {sv.sum():+.3f} = {base + sv.sum():+.3f} m/km", fontsize=10)
        f2.tight_layout(); c2 = FigureCanvasTkAgg(f2, master=win); c2.get_tk_widget().pack(fill="both", expand=True)
        def show_stability():
            sw = tk.Toplevel(win); sw.title("Stability of the importance ranking")
            ttk.Label(sw, text="How stable is the ranking when the road sections used to fit the model are resampled?\n"
                               "30 refits on resampled sections; importance measured on the sections left out of each refit (permutation, m/km). "
                               "A wide range or a low top-5 share means the position of the input is not reliable.",
                      wraplength=700, justify="left").pack(padx=8, pady=6)
            cols = ("Input", "Mean importance", "5th-95th percentile", "Median rank", "In top 5 (%)", "Between sections (%)")
            tv = ttk.Treeview(sw, columns=cols, show="headings", height=len(SHAP_STABILITY))
            for c, w in zip(cols, (170, 110, 150, 90, 90, 120)):
                tv.heading(c, text=c); tv.column(c, width=w, anchor="center")
            for k, m, lo, hi, rk, sh in SHAP_STABILITY:
                tv.insert("", "end", values=(NICE.get(k, k), f"{m:.4f}", f"{lo:.4f} to {hi:.4f}", f"{rk:g}", f"{sh*100:.0f}",
                                             f"{SHAP_BETWEEN[k]*100:.0f}" if k in SHAP_BETWEEN else ""))
            tv.pack(padx=8, pady=4)
            ttk.Label(sw, text="Source: Test A of the stability study on the saved XGBoost model (LTPP, 1,245 sections). "
                               "A stable rank does not make an input a cause of deterioration.", foreground="#555", wraplength=700).pack(pady=4)
        ttk.Button(win, text="Stability of the ranking", command=show_stability).pack(pady=2)
        ttk.Label(win, text="Red = pushes IRI up, blue = pushes IRI down.\n"
                            "* Grey = climate. In LTPP, climate is mixed with the region (soil, design, maintenance practice), so these bars show what the "
                            "model learned from the data, NOT a proven effect of temperature or rain on roughness.\n"
                            "[xx% between sections] = share of that input's SHAP variance that comes from differences between road sections. "
                            "A high share (climate and layer thicknesses are 85-95%) means the bar mostly tells sections apart; "
                            "only the time-varying inputs (horizon, age, current IRI) describe how one pavement changes over time.",
                  foreground="#555", wraplength=760, justify="center").pack(pady=4)

    def export():
        if "table" not in state:
            messagebox.showinfo("Export", "Press Predict first."); return
        fn = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                          initialfile="iri_forecast.csv", initialdir=default_dir())
        if not fn: return
        with open(fn, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Prepared with IRI Predictor", AUTHOR, UNIV]); w.writerow([])
            for k, label, unit, _ in FIELDS:
                w.writerow([label, state.get("cur_user", state["cur"]).get(k), unit])
            if not state.get("known", True):
                w.writerow(["Estimated present IRI", f"{state['cur']['iri_est']:.3f}", "m/km (low reliability)"])
            if state.get("known", True) and P.cv_line(state["h"]):
                w.writerow([P.cv_line(state["h"])])
            w.writerow([]); w.writerow(["horizon_years", "XGBoost_IRI", "LSTM_IRI", "XGBoost_low80", "XGBoost_high80", "XGBoost_condition_FHWA", "XGBoost_raw_model", "LSTM_raw_model"])
            for _, rw in state["table"].iterrows():
                has = not pd.isna(rw.hw)
                w.writerow([f"{rw.horizon_years:g}", f"{rw.XGBoost:.4f}", "" if pd.isna(rw.LSTM) else f"{rw.LSTM:.4f}",
                            f"{rw.XGBoost - rw.hw:.4f}" if has else "", f"{rw.XGBoost + rw.hw:.4f}" if has else "", classify_iri(float(rw.XGBoost))[0],
                            f"{rw.XGBoost_raw:.4f}", "" if pd.isna(rw.LSTM_raw) else f"{rw.LSTM_raw:.4f}"])
        messagebox.showinfo("Export", f"Saved:\n{fn}")

    def show_log(title, text):
        import datetime
        pros_text.config(state="normal")
        pros_text.insert("end", f"[{datetime.datetime.now():%Y-%m-%d %H:%M}]  {title}\n{text}\n\n" + "-" * 70 + "\n\n")
        pros_text.see("end"); pros_text.config(state="disabled")
        messagebox.showinfo(title, text)

    def prospective():
        xl = os.path.join(app_dir(), IRAQ_FILE)
        if not os.path.exists(xl):
            xl = filedialog.askopenfilename(title="Choose the Iraqi data file (Iraq_calibration_data.xlsx)", filetypes=[("Excel", "*.xlsx")], initialdir=default_dir())
            if not xl: return
        try:
            df = load_iraq_rows(xl); fr = prospective_forecast(P, df)
        except Exception as e:
            messagebox.showerror("Prospective forecast failed", f"{type(e).__name__}: {e}"); return
        import datetime
        out_fn = os.path.join(os.path.dirname(xl), f"prospective_forecast_FROZEN_{datetime.date.today():%Y%m%d}.csv")
        k = 1
        while os.path.exists(out_fn):                         # never overwrite an earlier frozen forecast
            out_fn = out_fn.replace(".csv", "").split("_v")[0] + f"_v{k}.csv"; k += 1
        fr.to_csv(out_fn, index=False, encoding="utf-8-sig")
        h5 = fr[fr.horizon_years == 5]
        cnt = h5.XGBoost_condition.value_counts().to_dict()
        cnt_f = h5.XGBoost_condition_FHWA.value_counts().to_dict()
        show_log("Prospective forecast saved",
            f"Saved (do not edit this file):\n{out_fn}\n\nSegments: {fr.section_id.nunique()}, horizons 1-5 years.\n"
            f"Mean forecast change after 5 years: {(h5.XGBoost - h5.iri_start).mean():+.2f} m/km.\n"
            f"Condition at 5 years (XGBoost), Roads and Bridges Directorate scale: {cnt}\n"
            f"Condition at 5 years (XGBoost), FHWA scale (23 CFR 490.313): {cnt_f}\n\n"
            f"Uncalibrated LTPP model (climate outside the LTPP range replaced by the nearest edge of the range).")

    def compare():
        import datetime
        xl = os.path.join(app_dir(), IRAQ_FILE)
        if not os.path.exists(xl):
            xl = filedialog.askopenfilename(title="Choose the Iraqi data file with the new measurement", filetypes=[("Excel", "*.xlsx")], initialdir=default_dir())
            if not xl: return
        fz = filedialog.askopenfilename(title="Choose the frozen forecast CSV", filetypes=[("CSV", "*.csv")],
                                        initialdir=os.path.dirname(xl))
        if not fz: return
        try:
            c = compare_with_frozen(P, pd.read_csv(fz), load_iraq_rows(xl))
        except Exception as e:
            messagebox.showerror("Comparison failed", f"{type(e).__name__}: {e}"); return
        if not c.empty:
            out_fn = os.path.join(os.path.dirname(xl), f"prospective_comparison_{datetime.datetime.now():%Y%m%d_%H%M}.csv")
            c.to_csv(out_fn, index=False, encoding="utf-8-sig")
        show_log("Comparison with the new measurement", summarize_comparison(c))

    def today_forecast():
        import datetime
        fz = filedialog.askopenfilename(title="Choose the frozen forecast CSV", filetypes=[("CSV", "*.csv")], initialdir=app_dir())
        if not fz: return
        try:
            t = frozen_at_date(pd.read_csv(fz), datetime.date.today())
        except Exception as e:
            messagebox.showerror("Failed", f"{type(e).__name__}: {e}"); return
        out_fn = os.path.join(os.path.dirname(fz), f"prospective_expected_{datetime.datetime.now():%Y%m%d_%H%M}.csv")
        t.to_csv(out_fn, index=False, encoding="utf-8-sig")
        lines = []
        for _, r in t.iterrows():
            if r.get("note"):
                lines.append(f"{r.section_id}: {r.note} ({r.years_since_start:.2f} years since the first measurement)")
            else:
                lines.append(f"{r.section_id}: expected IRI today ({r.date}, {r.years_since_start:.2f} years after the first measurement) = "
                             f"{r.expected_XGBoost:.2f} m/km (80% range {r.low80:.2f} to {r.high80:.2f}); no-change = {r.persistence:.2f}; class {r.expected_condition} (Directorate) / {r.expected_condition_FHWA} (FHWA)")
        show_log("Frozen forecast for today",
                 "Taken from the frozen file only (nothing recomputed). Measure the road, then use button 2 to see if it was right.\n\n"
                 + "\n".join(lines) + f"\n\nSaved: {out_fn}")

    def calibrate():
        xl = os.path.join(app_dir(), IRAQ_FILE)
        if not os.path.exists(xl):
            xl = filedialog.askopenfilename(title="Choose the local data file (same format as Iraq_calibration_data.xlsx)", filetypes=[("Excel", "*.xlsx")], initialdir=default_dir())
            if not xl: return
        try:
            df = load_iraq_rows(xl); pairs = build_local_pairs(P, df)
            ok, report = local_data_report(P, df, pairs)
            if not ok:
                messagebox.showinfo("Local calibration: not enough data yet", report); return
            R, fit, verdict, scheme = local_calibration(P, pairs)
            out = save_local_calibration(os.path.dirname(xl), R, fit, verdict, scheme, pairs)
        except Exception as e:
            messagebox.showerror("Local calibration", f"{type(e).__name__}: {e}"); return
        pool = R[R.test_unit == "ALL (pooled)"]
        tab = "\n".join(f"  {r.method:<28} RMSE {r.RMSE:.3f}   bias {r.bias:+.3f}   gain vs no-change {r.gain_vs_persistence_pct:+.1f}%" for r in pool.itertuples())
        show_log("Local calibration (held-out evaluation)",
                 f"Pairs: {len(pairs)} from {pairs.section_id.nunique()} sections. Test scheme: {scheme}.\n\nPooled result on held-out data (m/km):\n{tab}\n\n{verdict}\n\n"
                 f"Short intervals can differ by about the size of the measurement error of the device (around 0.1 m/km), so small gains are not conclusive.\n"
                 f"Saved in a new folder (nothing overwritten):\n{out}\nThe folder also has a readable report (local_calibration_report.docx).")

    def _clean(v):
        if isinstance(v, (np.floating, float)):
            return None if np.isnan(v) else float(v)
        return v

    def save_project():
        from tkinter import simpledialog
        import datetime
        fn = filedialog.asksaveasfilename(defaultextension=".iriproj", filetypes=[("IRI project", "*.iriproj")], initialfile="iri_project.iriproj",
                                          title="Save the project (inputs and results)", initialdir=default_dir())
        if not fn: return
        title = simpledialog.askstring("Project", "Name or note for this project (optional):", parent=root) or ""
        data = dict(program="IRI Predictor", version=APP_VERSION, saved=datetime.datetime.now().isoformat(timespec="seconds"), title=title,
                    mode=mode.get(), inputs={k: e.get() for k, e in entries.items()}, horizon=e_h.get(), history=t_hist.get("1.0", "end").strip(),
                    floor=bool(floor_var.get()), city=city_cb.get(), esal_auto=bool(auto["on"]))
        if "table" in state:
            tb = state["table"]
            data["results"] = dict(h=_clean(state["h"]), known=bool(state["known"]), message=state.get("msg", ""),
                                   table=[{c: _clean(v) for c, v in r.items()} for r in tb[["horizon_years", "XGBoost", "LSTM", "hw"]].to_dict("records")])
        try:
            with open(fn, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
        except Exception as e:
            messagebox.showerror("Save project", f"{type(e).__name__}: {e}"); return
        messagebox.showinfo("Save project", f"Saved:\n{fn}\n\nUse 'Open project' to bring the inputs and the forecast back.")

    def open_project():
        fn = filedialog.askopenfilename(title="Open a project", filetypes=[("IRI project", "*.iriproj"), ("All files", "*.*")], initialdir=default_dir())
        if not fn: return
        try:
            with open(fn, encoding="utf-8") as fh:
                data = json.load(fh)
            ins = data["inputs"]
        except Exception as e:
            messagebox.showerror("Open project", f"This file is not an IRI Predictor project.\n{type(e).__name__}: {e}"); return
        try:
            mode.set(data.get("mode", "known"))
            for k, e in entries.items():
                e.config(state="normal"); e.delete(0, "end"); e.insert(0, str(ins.get(k, "")))
            e_h.delete(0, "end"); e_h.insert(0, str(data.get("horizon", "5")))
            t_hist.config(state="normal"); t_hist.delete("1.0", "end"); t_hist.insert("1.0", data.get("history", ""))
            floor_var.set(bool(data.get("floor", True)))
            if data.get("city") in PRESETS:
                city_cb.set(data["city"])
            auto["on"] = bool(data.get("esal_auto", True)); refresh_esal()
            if mode.get() == "unknown":
                entries["iri"].delete(0, "end"); entries["iri"].config(state="disabled"); t_hist.config(state="disabled")
        except Exception as e:
            messagebox.showerror("Open project", f"{type(e).__name__}: {e}"); return
        predict()
        note = ""
        try:
            old = data.get("results")
            if old and "table" in state:
                o0 = float(old["table"][0]["XGBoost"]); n0 = float(state["table"].iloc[0].XGBoost)
                note = (f"\n\nSaved XGBoost forecast: {o0:.2f} m/km.  Recomputed now: {n0:.2f} m/km." +
                        ("" if abs(o0 - n0) < 0.005 else "\nThey differ: the model files are not the same as when the project was saved."))
        except Exception:
            pass
        messagebox.showinfo("Open project", f"Project opened" + (f": {data.get('title')}" if data.get("title") else "") +
                            f"\nSaved on {data.get('saved', '?')} with version {data.get('version', '?')}. The forecast was recomputed from the inputs." + note)

    def report():
        import datetime
        if "cur" not in state or "table" not in state:
            messagebox.showinfo("Report", "Press Predict first."); return
        fn = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF (one page)", "*.pdf"), ("Word", "*.docx")],
                                          initialfile="iri_forecast_report", title="Save the forecast report", initialdir=default_dir())
        if not fn: return
        from tkinter import simpledialog
        title = simpledialog.askstring("Report", "Road / section name for the heading (optional):", parent=root) or ""
        try:
            known, h = state.get("known", True), state["h"]
            if known:
                sv, base = P.shap_row(state["cur"], h)
            else:
                sv, base = P.shap_level(state["cur"], h, state["with_iri0"])
            cu, cc = state.get("cur_user", state["cur"]), state["cur"]
            ins = []
            for k, label, unit, _ in FIELDS:
                v = cu.get(k)
                if k == "iri" and not known:
                    txt = f"not measured (estimated {cc.get('iri_est', float('nan')):.2f})"
                else:
                    txt = "-" if v is None else f"{v:g}"
                    if k in CLIMATE_KEYS and v is not None and cc.get(k) is not None and abs(cc[k] - v) > 1e-9:
                        txt += f" (model used {cc[k]:.3g})"
                ins.append((f"{label.split(' (')[0].replace('Cumulative ESAL', 'Cumulative ESAL')} ({unit})", txt))
            ins += [("Forecast horizon (years)", f"{h:g}"), ("Mode", "recent IRI available" if known else "no recent IRI (level model)")]
            tb = state["table"].sort_values("horizon_years").drop_duplicates("horizon_years")
            head = ["Model"] + [f"{x:g}" for x in tb.horizon_years]
            rows = [["XGBoost"] + [f"{v:.2f}" for v in tb.XGBoost],
                    ["LSTM"] + ([f"{v:.2f}" for v in tb.LSTM] if known else ["n/a"] * len(tb)),
                    ["Condition (FHWA)"] + [classify_iri(float(v))[0] for v in tb.XGBoost]]
            pt = state["table"].iloc[0]
            xcl, xcol = classify_iri(float(pt.XGBoost))
            lines = []
            if known:
                lc = classify_iri(float(pt.LSTM))[0]
                lines.append(f"LSTM: {pt.LSTM:.2f} m/km ({lc})")
                if not pd.isna(pt.hw):
                    lines.append(f"XGBoost {int(round(100 * (1 - P.interval.get('alpha', 0.2))))}% range: {pt.XGBoost - pt.hw:.2f} to {pt.XGBoost + pt.hw:.2f} m/km")
                lines.append(f"Change from the latest IRI ({cc['iri']:.2f}): {pt.XGBoost - cc['iri']:+.2f} m/km")
            else:
                lines.append(f"Estimated present IRI: {cc['iri_est']:.2f} m/km (LOW reliability)")
            lines.append("Scale: FHWA, 23 CFR 490.313 (m/km): Good < 1.50, Fair 1.50-2.68, Poor > 2.68")
            cvd = state["cv"]
            curve = dict(age=(cc["age"] + cvd.horizon_years).values, XGBoost=cvd.XGBoost.values,
                         LSTM=cvd.LSTM.values if known else None, hw=cvd.hw.values if (known and not cvd.hw.isna().all()) else None)
            iri_now = float(cc["iri"]) if known else float(cc["iri_est"])
            explain = shap_sentences(sv, h, known) + "\n" + state.get("msg", "")
            R = dict(date=f"{datetime.date.today():%Y-%m-%d}", title=title, known=known, h=h, age=cc["age"], iri_now=iri_now, xgb=float(pt.XGBoost),
                     xgb_class=xcl, xgb_color=xcol, inputs=ins, result_lines=lines, year_head=head, year_rows=rows, curve=curve, sv=sv, explain=explain)
            if fn.lower().endswith(".docx"):
                try:
                    write_report_docx(fn, R)
                except ImportError:
                    fn = fn[:-5] + ".pdf"; write_report_pdf(fn, R)
                    messagebox.showinfo("Report", "python-docx is not installed, so the report was saved as PDF instead.")
            else:
                write_report_pdf(fn, R)
        except Exception as e:
            messagebox.showerror("Report", f"{type(e).__name__}: {e}"); return
        messagebox.showinfo("Report", f"Saved:\n{fn}")

    def batch_template():
        fn = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")], initialfile="batch_forecast_template.xlsx",
                                          title="Save the batch template", initialdir=default_dir())
        if not fn: return
        try:
            write_batch_template(fn)
        except Exception as e:
            messagebox.showerror("Batch template", f"{type(e).__name__}: {e}"); return
        messagebox.showinfo("Batch template", f"Saved:\n{fn}\n\nFill one row per section (see the sheet 'Columns'), then use 'Batch forecast'.")

    def batch_run():
        import datetime
        src = filedialog.askopenfilename(title="Choose the Excel or CSV file with the sections", filetypes=[("Excel or CSV", "*.xlsx *.xls *.csv")], initialdir=default_dir())
        if not src: return
        try:
            if src.lower().endswith(".csv"):
                df = pd.read_csv(src, encoding="utf-8-sig")
            else:
                xl_ = pd.ExcelFile(src)
                df = xl_.parse("Data" if "Data" in xl_.sheet_names else xl_.sheet_names[0])
            df = df.dropna(how="all")
            try:
                dh = to_float(e_h.get()) or 5.0
            except ValueError:
                dh = 5.0
            res = batch_forecast(P, df, PRESETS, default_h=dh, floor=floor_var.get())
        except Exception as e:
            messagebox.showerror("Batch forecast", f"{type(e).__name__}: {e}"); return
        if res.empty:
            messagebox.showinfo("Batch forecast", "The file has no rows."); return
        out_fn = os.path.join(os.path.dirname(src), f"batch_forecast_results_{datetime.datetime.now():%Y%m%d_%H%M%S}.xlsx")
        try:
            res.to_excel(out_fn, index=False)
        except Exception:
            out_fn = out_fn.replace(".xlsx", ".csv"); res.to_csv(out_fn, index=False, encoding="utf-8-sig")
        n_ok = int((res.status == "OK").sum()); n_bad = len(res) - n_ok
        msg = f"{n_ok} of {len(res)} sections forecast."
        if n_bad:
            bad = res[res.status != "OK"].head(6)
            msg += f"\n{n_bad} row(s) skipped:\n" + "\n".join(f"  {r.section_id}: {r.status}" for r in bad.itertuples())
            if n_bad > 6: msg += "\n  ..."
        if n_ok:
            ok = res[res.status == "OK"]
            msg += "\n\nCondition (FHWA) at the horizon: " + str(ok.condition_FHWA.value_counts().to_dict())
        msg += f"\n\nSaved (new file, nothing overwritten):\n{out_fn}"
        messagebox.showinfo("Batch forecast", msg)

    scen = {}
    def keep_a():
        if "cur" not in state or not state.get("known", True):
            messagebox.showinfo("Scenario A", "Press Predict first (with a recent IRI measurement)."); return
        scen["A"] = dict(cur=dict(state["cur_user"]), cv=state["cv"].copy(), h=state["h"], table=state["table"].copy())
        messagebox.showinfo("Scenario A", "Current forecast kept as scenario A.\nChange the inputs (for example traffic or layer thickness), press Predict, then press 'Compare with A'.")

    def compare_a():
        if "A" not in scen:
            messagebox.showinfo("Compare", "Press 'Keep as A' after a forecast first."); return
        if "cur" not in state or not state.get("known", True):
            messagebox.showinfo("Compare", "Press Predict first (with a recent IRI measurement)."); return
        A, B = scen["A"], dict(cur=dict(state["cur_user"]), cv=state["cv"], h=state["h"], table=state["table"])
        cw = tk.Toplevel(root); cw.title("Scenario A against the current forecast")
        fg = Figure(figsize=(8.6, 4.4), dpi=100); ac_ = fg.add_subplot(111)
        for lab, S, col in (("A", A, "#7f7f7f"), ("Current", B, "#1f6f3f")):
            c_ = S["cv"]; x_ = S["cur"]["age"] + c_.horizon_years
            ac_.plot(x_, c_.XGBoost, color=col, label=f"{lab} (XGBoost)")
            if "hw" in c_ and c_.hw.notna().all():
                ac_.fill_between(x_, c_.XGBoost - c_.hw, c_.XGBoost + c_.hw, color=col, alpha=.12)
        ac_.set(xlabel="Pavement age (years)", ylabel="IRI (m/km)", title="IRI forecast: scenario A against the current inputs")
        ac_.grid(alpha=.3); ac_.legend(); fg.tight_layout()
        FigureCanvasTkAgg(fg, master=cw).get_tk_widget().pack(fill="both", expand=True)
        changed = [f"{lab} {A['cur'].get(k)} -> {B['cur'].get(k)}" for k, lab, _u, _h in FIELDS
                   if A["cur"].get(k) != B["cur"].get(k) and (A["cur"].get(k) is not None or B["cur"].get(k) is not None)]
        if A["h"] != B["h"]:
            changed.append(f"Horizon {A['h']:g} -> {B['h']:g} years")
        ta, tb = A["table"], B["table"]
        yrs = sorted(set(ta.horizon_years.round(2)) & set(tb.horizon_years.round(2)))
        lines = [f"Year +{y:g}: A {float(ta[ta.horizon_years.round(2) == y].XGBoost.iloc[0]):.2f}, current {float(tb[tb.horizon_years.round(2) == y].XGBoost.iloc[0]):.2f} m/km" for y in yrs if y > 0]
        ttk.Label(cw, text="Inputs changed: " + ("; ".join(changed) if changed else "none") + "\n" + "\n".join(lines[:12]) +
                  "\nThe two forecasts come from the same model; a difference shows what the model learned from LTPP for that change, "
                  "not a proven effect, and it is smaller than the 80% range in most cases.", wraplength=820, justify="left").pack(padx=8, pady=6)

    def validity():
        vw = tk.Toplevel(root); vw.title("Validation and limits of the forecast")
        ttk.Label(vw, text="How much better is the forecast than simply keeping the last measured IRI?  It depends on how the model is tested.",
                  font=("Segoe UI", 10, "bold"), wraplength=760, justify="left").pack(padx=8, pady=6)
        cols = ("Test", "Gain over no-change (%)", "Meaning")
        tv = ttk.Treeview(vw, columns=cols, show="headings", height=len(VALIDITY_ROWS))
        for c, w_ in zip(cols, (300, 150, 380)):
            tv.heading(c, text=c); tv.column(c, width=w_, anchor="w" if c != cols[1] else "center")
        for t_, g_, m_ in VALIDITY_ROWS:
            tv.insert("", "end", values=(t_, f"{g_:+.1f}", m_))
        tv.pack(padx=8, pady=4)
        ttk.Label(vw, text=VALIDITY_NOTE, foreground="#555", wraplength=820, justify="left").pack(padx=8, pady=6)

    def about():
        messagebox.showinfo("About",
            f"IRI Predictor  -  version {APP_VERSION}\n\nXGBoost + LSTM trained on LTPP data (pairs of visits in the same pavement life cycle).\n"
            f"XGBoost was the more accurate model in 5-fold grouped cross-validation.\n\n"
            f"Forecast range: {HMIN:g} to {P.HMAX:g} years.\n"
            f"The shaded band is an 80% prediction range (split conformal, from cross-validation on unseen sections); it widens with the horizon.\n"
            f"Inputs outside the LTPP training range are flagged as extrapolation.\n"
            f"If no recent IRI measurement is available, a separate level model (XGBoost) estimates present and future IRI with LOWER accuracy.\n"
            f"Batch forecast: many sections from one Excel file (use the template). City preset: climate boxes from iraq_climate_presets.csv.\n"
            f"Save/Open project: keep a section and its forecast in a .iriproj file. Report: one-page PDF or Word with inputs, result, curve and SHAP.\n"
            f"Climate boxes start with example values for a hot Iraqi climate (27.4 C, 40.0 C, 159 mm); edit them for your site.\n"
            f"Trained on LTPP (US/Canada) data only; not validated on Iraqi roads.\n\n"
            f"{AUTHOR}\n{DEPT}\n{UNIV}\n{SUPERVISOR}")

    # buttons of the Forecast tab live in a bar at the bottom of that tab, so they are always visible
    bar = ttk.Frame(tab_fc, padding=(6, 4)); bar.pack(side="bottom", fill="x", before=body)
    for txt, cmd, key, kw in (("Predict", predict, "predict", dict(style="Accent.TButton")), ("SHAP", explain, "shap", {}),
                              ("Report", report, "report", {}), ("Export CSV", export, "export", {}),
                              ("Save project", save_project, "save_proj", {}), ("Open project", open_project, "open_proj", {}),
                              ("Batch forecast", batch_run, "batch", {}), ("Batch template", batch_template, "batch_tpl", {}),
                              ("Reset", set_defaults, "reset", {}), ("Keep as A", keep_a, "keep_a", {}), ("Compare with A", compare_a, "compare_a", {}), ("Validity", validity, "validity", {}), ("About", about, "about", {})):
        b = ttk.Button(bar, text=txt, command=cmd, **kw); b.pack(side="left", padx=2, ipadx=8 if key == "predict" else 0)
        Tip(b, HELP[key])

    # ---- Prospective forecast tab
    ttk.Label(tab_pr, text="Prospective forecast: a forecast made now and checked later", font=("Segoe UI", 13, "bold")).pack(anchor="w")
    ttk.Label(tab_pr, text=PROSPECTIVE_INTRO, justify="left", wraplength=1050).pack(anchor="w", pady=(6, 10))
    ttk.Label(tab_pr, text=SCALE_TEXT_IRAQ, foreground="#555", font=("Segoe UI", 8)).pack(anchor="w", pady=(0, 6))
    pb = ttk.Frame(tab_pr); pb.pack(anchor="w", pady=(0, 8))
    b1 = ttk.Button(pb, text="1. Save frozen forecast", command=prospective, style="Accent.TButton"); b1.pack(side="left", padx=(0, 8), ipadx=10)
    b3 = ttk.Button(pb, text="What does the frozen forecast say for today?", command=today_forecast); b3.pack(side="left", padx=4, ipadx=10)
    b2 = ttk.Button(pb, text="2. Compare with new measurement", command=compare); b2.pack(side="left", padx=4, ipadx=10)
    b4 = ttk.Button(pb, text="3. Local calibration", command=calibrate); b4.pack(side="left", padx=4, ipadx=10)
    Tip(b4, HELP["calib"])
    Tip(b3, HELP["today"])
    Tip(b1, HELP["prosp"]); Tip(b2, HELP["compare"])
    ttk.Label(tab_pr, text="Results of this session:", foreground="#555").pack(anchor="w")
    pf = ttk.Frame(tab_pr); pf.pack(fill="both", expand=True)
    pros_text = tk.Text(pf, height=12, wrap="word", font=("Consolas", 10), state="disabled")
    ps = ttk.Scrollbar(pf, command=pros_text.yview); pros_text.config(yscrollcommand=ps.set)
    ps.pack(side="right", fill="y"); pros_text.pack(side="left", fill="both", expand=True)

    # ---- Road view tab: schematic 3D road block (illustrative)
    ttk.Label(tab_rv, text="Road view: layers and surface (schematic 3D)", font=("Segoe UI", 13, "bold")).pack(anchor="w")
    ttk.Label(tab_rv, text=ROAD_NOTE, justify="left", wraplength=1050, foreground="#555").pack(anchor="w", pady=(2, 6))
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection; also tells PyInstaller to bundle it)
    rv_fig = Figure(figsize=(9.5, 5.2), dpi=100)
    rv_a1 = rv_fig.add_subplot(121, projection="3d"); rv_a2 = rv_fig.add_subplot(122, projection="3d")
    rv_canvas = FigureCanvasTkAgg(rv_fig, master=tab_rv); rv_canvas.get_tk_widget().pack(fill="both", expand=True)
    RV = {"data": None}
    def road_draw(_e=None):
        d = RV["data"]
        if d is None:
            rv_a1.clear(); rv_a2.clear(); rv_a1.set_axis_off(); rv_a2.set_axis_off()
            rv_fig.text(0.5, 0.5, "Press Predict in the Forecast tab to draw the road.", ha="center", va="center", fontsize=11, transform=rv_fig.transFigure)
        else:
            for t_ in list(rv_fig.texts):
                t_.remove()
            for lg in list(rv_fig.legends):
                lg.remove()
            n1, c1 = classify_iri(d["now"])[:2]; n2, c2 = classify_iri(d["future"])[:2]
            handles = draw_road3d(rv_a1, d["ac"], d["base"], d["sub"], d["now"], f"Now: IRI {d['now']:.2f} m/km ({n1})", title_color=c1)
            draw_road3d(rv_a2, d["ac"], d["base"], d["sub"], d["future"], f"After {d['h']:g} years (forecast): IRI {d['future']:.2f} m/km ({n2})", title_color=c2)
            rv_fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
        rv_canvas.draw_idle()
    def road_update(cur, iri_now, iri_future, h, known):
        RV["data"] = dict(ac=cur.get("ac"), base=cur.get("base"), sub=cur.get("sub"), now=iri_now, future=iri_future, h=h, known=known)
        road_draw()
    road_draw()

    # ---- Learn tab (v9)
    ttk.Label(tab_ln, text=LEARN_TITLE, font=("Segoe UI", 13, "bold")).pack(anchor="w")
    ttk.Label(tab_ln, text=LEARN_INTRO, justify="left", wraplength=1050).pack(anchor="w", pady=(2, 6))
    lbody = ttk.Frame(tab_ln); lbody.pack(fill="both", expand=True)
    lst = tk.Listbox(lbody, width=30, exportselection=False, font=("Segoe UI", 10), activestyle="none")
    lessons = [L_ for L_ in LESSONS if L_["key"] in ("time", "drain") or L_["key"] in P.ranges]
    for L_ in lessons:
        lst.insert("end", L_["title"])
    lst.pack(side="left", fill="y", padx=(0, 10))
    lright = ttk.Frame(lbody); lright.pack(side="left", fill="both", expand=True)
    l_txt_box = ttk.Frame(lright)
    l_txt = tk.Text(l_txt_box, wrap="word", height=9, font=("Segoe UI", 10), padx=8, pady=4, spacing1=2, spacing3=2)
    l_sb = ttk.Scrollbar(l_txt_box, orient="vertical", command=l_txt.yview); l_txt.configure(yscrollcommand=l_sb.set)
    l_txt.tag_config("h", font=("Segoe UI", 10, "bold"), foreground=NAVY)
    l_txt.tag_config("clear", font=("Segoe UI", 10, "bold"), foreground="#2e7d32")
    l_txt.tag_config("unclear", font=("Segoe UI", 10, "bold"), foreground="#b8860b")
    l_txt.tag_config("cond", font=("Segoe UI", 10, "bold"), foreground="#1565c0")
    l_txt.tag_config("rtl", justify="right")
    l_sb.pack(side="right", fill="y"); l_txt.pack(side="left", fill="both", expand=True); l_txt_box.pack(fill="x")      # text scrolls, so the chart below keeps its height
    STUDY = load_factor_study()
    def show_band():
        """window with the learned effect of the selected factor and its resampling band (shap_dependence_bands.csv)"""
        L_ = LN["L"]; bd = STUDY.get("shap_dependence_bands.csv")
        if L_ is None or bd is None:
            return
        fk = STUDY_KEY.get(L_["key"], L_["key"]); d = bd[bd.factor == fk].sort_values("bin")
        if d.empty:
            return
        w = tk.Toplevel(root); w.title("Stability of the learned effect: " + L_["title"])
        fg = Figure(figsize=(6.2, 3.8), dpi=100); ax = fg.add_subplot(111)
        ax.fill_between(d.value_median, d.shap_p05, d.shap_p95, color="#9ec1e0", alpha=0.7, label="5-95% over 30 refits on resampled sections")
        ax.plot(d.value_median, d.shap_full, color="#1f4e79", marker="o", ms=4, label="model fitted on all data"); ax.axhline(0, color="k", lw=0.7)
        ax.set_xlabel(L_["xlabel"] or fk); ax.set_ylabel("Contribution to the forecast change in IRI (m/km, SHAP)")
        ax.set_title("Above zero: pushes the forecast up. A band that includes zero: the data do not settle the sign.", fontsize=8)
        ax.grid(alpha=0.3); ax.legend(fontsize=7); fg.tight_layout()
        cv = FigureCanvasTkAgg(fg, master=w); cv.get_tk_widget().pack(fill="both", expand=True); cv.draw()
    l_btn = ttk.Button(lright, text="Show stability curve of this factor", command=show_band)
    if STUDY.get("shap_dependence_bands.csv") is not None:
        l_btn.pack(anchor="w", pady=(0, 2))
    # the note is packed FIRST at the bottom, so the chart can never push it out of the window
    l_note = ttk.Label(lright, text=LEARN_BASE_NOTE, foreground="#555", wraplength=760, justify="left", font=("Segoe UI", 8)); l_note.pack(side="bottom", anchor="w")
    l_dyn = ttk.Frame(lright); l_dyn.pack(fill="both", expand=True)
    sl_row = ttk.Frame(l_dyn); sl_row.pack(fill="x", pady=(6, 0))
    l_xlab = ttk.Label(sl_row, text="", width=34); l_xlab.pack(side="left")
    l_val = tk.DoubleVar(value=0.0)
    l_scale = ttk.Scale(sl_row, from_=0, to=1, variable=l_val, orient="horizontal", length=360); l_scale.pack(side="left", padx=6)
    l_valtxt = ttk.Label(sl_row, text="", width=14); l_valtxt.pack(side="left")
    ttk.Label(sl_row, text="Horizon (years)").pack(side="left", padx=(14, 4))
    l_h = ttk.Spinbox(sl_row, from_=1, to=int(P.HMAX), width=4); l_h.set("5"); l_h.pack(side="left")
    l_res = ttk.Label(l_dyn, text="", font=("Segoe UI", 10, "bold")); l_res.pack(anchor="w", pady=(4, 0))
    l_fig = Figure(figsize=(6.4, 2.5), dpi=100); l_ax = l_fig.add_subplot(111)
    l_canvas = FigureCanvasTkAgg(l_fig, master=l_dyn); l_canvas.get_tk_widget().configure(height=260); l_canvas.get_tk_widget().pack(fill="both", expand=True)
    def _lrefit(_e=None):
        try:
            l_fig.tight_layout(); l_canvas.draw_idle()
        except Exception:
            pass
    l_canvas.get_tk_widget().bind("<Configure>", _lrefit, add="+")
    l_nocurve = ttk.Label(lright, text=NOCURVE_TEXT, foreground="#8a4b00", wraplength=760, justify="left", font=("Segoe UI", 10), padding=10)
    LN = {"cur": whatif_base(P), "L": None, "lo": 0.0, "hi": 1.0}

    def learn_draw(*_):
        L_ = LN["L"]
        if L_ is None:
            return
        key = L_["key"]; lo, hi = LN["lo"], LN["hi"]
        try:
            H_ = min(float(P.HMAX), max(HMIN, float(l_h.get())))
        except ValueError:
            H_ = 5.0
        v = lo + (hi - lo) * float(l_val.get())
        xs = np.linspace(lo, hi, 40) if key != "time" else np.linspace(HMIN, float(P.HMAX), 40)
        try:
            ys = whatif_curve(P, LN["cur"], key, xs, H_)
            if key == "time":
                yv = float(whatif_curve(P, LN["cur"], key, [v], H_)[0]); y0 = LN["cur"]["iri"]
            else:
                yv = float(whatif_curve(P, LN["cur"], key, [v], H_)[0]); y0 = float(whatif_curve(P, LN["cur"], key, [LN["cur"][key]], H_)[0])
        except Exception as e:
            l_res.config(text=f"Cannot compute: {type(e).__name__}: {e}"); return
        l_ax.clear()
        if key in ("time", "kesal"):                     # these two are forced to rise by a monotone constraint: the curve is smooth and reliable
            l_ax.plot(xs, ys, lw=2, color="#1565c0")
        else:                                           # free factors: the raw curve is bumpy (mixed with region effects), so show the general trend
            ok_ = L_["data"].startswith("CLEAR")
            cf = np.polyfit(xs, ys, 1)
            yv = float(np.polyval(cf, v)); y0 = float(np.polyval(cf, float(LN["cur"][key])))   # numbers follow the trend line, so the dot sits on it
            l_ax.plot(xs, np.polyval(cf, xs), lw=2.4, color="#1565c0" if ok_ else "#757575", ls="-" if ok_ else "--",
                      label="general trend of the model response" if ok_ else "trend: NOT reliable, do not read as a rule")
            l_ax.legend(fontsize=7, loc="best")
        if key != "time":                               # same vertical span for every factor, so a small effect looks small
            mid = float(np.mean([np.min(ys), np.max(ys)])); span = max(float(np.max(ys) - np.min(ys)) * 1.2, 0.4)
            l_ax.set_ylim(mid - span / 2, mid + span / 2)
        l_ax.axvline(v, color="#c62828", ls="--", lw=1)
        l_ax.plot([v], [yv], "o", color="#c62828")
        l_ax.set_xlabel(L_["xlabel"]); l_ax.set_ylabel("Forecast IRI (m/km)"); l_ax.grid(alpha=0.3)
        l_ax.set_title(("IRI growth with time for a typical section" if key == "time" else f"Forecast IRI at {H_:g} years for a typical section"), fontsize=9)
        l_fig.tight_layout(); l_canvas.draw()
        l_valtxt.config(text=f"{v:.4g} {L_['unit']}")
        if key == "time":
            l_res.config(text=f"Forecast IRI after {v:.2f} years = {yv:.2f} m/km (latest IRI of the typical section = {y0:.2f}).")
        else:
            l_res.config(text=f"Forecast IRI at {H_:g} years = {yv:.2f} m/km  ({yv - y0:+.2f} compared with the typical value of this factor).")

    def learn_select(_e=None):
        sel = lst.curselection()
        if not sel:
            return
        L_ = lessons[sel[0]]; LN["L"] = L_; key = L_["key"]
        if key in CURVE_KEYS:
            l_nocurve.pack_forget(); l_dyn.pack(fill="both", expand=True)
        else:
            l_dyn.pack_forget(); l_nocurve.pack(fill="x")
        if key == "time":
            LN["lo"], LN["hi"] = HMIN, float(P.HMAX)
        else:
            LN["lo"], LN["hi"] = learn_range(P, key, (0.0, 1.0))
            if key in ("ac", "base"):               # keep to the thickness range that LTPP covers well (up to about twice the median)
                LN["hi"] = min(LN["hi"], 2.0 * float(LN["cur"][key]))
            if key == "iri0":                       # initial IRI cannot be above the latest IRI of the typical section
                LN["hi"] = min(LN["hi"], float(LN["cur"]["iri"]))
        base_v = HMIN if key == "time" else float(LN["cur"].get(key) or LN["lo"])
        l_val.set(0.5 if key == "time" else (base_v - LN["lo"]) / max(LN["hi"] - LN["lo"], 1e-9))
        l_xlab.config(text=L_["xlabel"] + ":")
        l_h.config(state="disabled" if key == "time" else "normal")
        l_txt.config(state="normal"); l_txt.delete("1.0", "end")
        l_txt.insert("end", L_["title"] + "\n", "h")
        l_txt.insert("end", "Engineering: ", "h"); l_txt.insert("end", L_["eng"] + "\n")
        tag = "clear" if L_["data"].startswith("CLEAR") else ("unclear" if L_["data"].startswith("UNCLEAR") else "h")
        l_txt.insert("end", "What the LTPP data show: ", "h")
        _w, _sp, _rest = L_["data"].partition(" ")
        l_txt.insert("end", _w, tag); l_txt.insert("end", _sp + _rest + "\n")
        l_txt.insert("end", "Limits: ", "h"); l_txt.insert("end", L_["limits"])
        for _t, _s in study_lines(STUDY, key):
            if _s.startswith("Stability study"):
                l_txt.insert("end", "\n")
            l_txt.insert("end", _s, _t)
        if key in ("mat", "t_hot", "precip", "hum"):
            lo_, hi_ = LN["lo"], LN["hi"]
            l_txt.insert("end", f"\nRange of the training data for this factor: {fmt_range(lo_)} to {fmt_range(hi_)}.")
        l_txt.config(state="disabled")
        if key in CURVE_KEYS:
            learn_draw()

    lst.bind("<<ListboxSelect>>", learn_select)
    l_scale.config(command=lambda _v: learn_draw())
    l_h.bind("<Return>", learn_draw); l_h.bind("<FocusOut>", learn_draw); l_h.config(command=learn_draw)
    lst.selection_set(0); learn_select()

    # ---- Guide tab (read-only, scrollable)
    gf = ttk.Frame(tab_gd); gf.pack(fill="both", expand=True)
    g_text = tk.Text(gf, wrap="word", font=("Segoe UI", 10), padx=14, pady=10, spacing1=2, spacing3=2)
    gs = ttk.Scrollbar(gf, command=g_text.yview); g_text.config(yscrollcommand=gs.set)
    gs.pack(side="right", fill="y"); g_text.pack(side="left", fill="both", expand=True)
    g_text.tag_config("h1", font=("Segoe UI", 14, "bold"), foreground=NAVY, spacing1=10)
    g_text.tag_config("h2", font=("Segoe UI", 11, "bold"), foreground=NAVY, spacing1=8)
    g_text.tag_config("b", font=("Segoe UI", 10, "bold"))
    g_text.tag_config("rtl", justify="right")
    def render_guide():
        g_text.config(state="normal"); g_text.delete("1.0", "end")
        for kind, txt in guide_blocks():
            g_text.insert("end", txt + "\n", kind)
        g_text.config(state="disabled")
    render_guide()
    root.bind("<Return>", lambda e: predict() if nb.index("current") == 0 else None)
    root.mainloop()
