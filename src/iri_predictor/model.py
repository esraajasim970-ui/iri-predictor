"""Trained models and the predictor."""
import os
import json
import numpy as np
import pandas as pd

# ----------------------------------------------------------------- models
class StandardScalerJSON:
    """Standardisation with the mean and scale stored in a JSON file (no pickle, no scikit-learn version dependence)."""
    def __init__(self, cfg):
        self.mean_ = np.asarray(cfg["mean"], dtype=float)
        self.scale_ = np.asarray(cfg["scale"], dtype=float)

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_


class Predictor:
    def __init__(self, folder):
        os.environ["PYTORCH_JIT"] = "0"     # TorchScript is not needed (eager mode); inside the packaged exe torch cannot read its own source code
        import joblib, torch, torch.nn as nn, xgboost as xgb
        import sklearn.preprocessing  # noqa: F401  (needed to unpickle the scaler; also tells PyInstaller to bundle it)
        self.torch = torch
        self.folder = folder
        with open(os.path.join(folder, "model_config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.XGB_FEATS = self.cfg["XGB_FEATS"]; self.STEP_FEATS = self.cfg["STEP_FEATS"]
        self.K = int(self.cfg["K"]); self.HMAX = float(self.cfg["HMAX"]); self.hum_med = float(self.cfg["hum_median"])
        self.ranges = self.cfg["input_ranges"]
        # cross-validated accuracy table (R2 / RMSE by horizon class), written by the training notebook
        self.cv = None
        pc = os.path.join(folder, "metrics_cv5_by_section.csv")
        if os.path.exists(pc):
            try:
                self.cv = pd.read_csv(pc)
            except Exception:
                self.cv = None
        # optional 80% prediction interval (from IRI_Strengthening.ipynb -> interval_config.json)
        self.interval = None
        pi = os.path.join(folder, "interval_config.json")
        if os.path.exists(pi):
            with open(pi, encoding="utf-8") as f:
                self.interval = json.load(f)

        self.xgb = xgb.XGBRegressor()
        self.xgb.load_model(os.path.join(folder, "xgb_iri.json"))
        scaler_json = os.path.join(folder, "lstm_scaler.json")
        if os.path.exists(scaler_json):
            with open(scaler_json, encoding="utf-8") as f:
                self.scaler = StandardScalerJSON(json.load(f))
        else:
            self.scaler = joblib.load(os.path.join(folder, "lstm_scaler.pkl"))

        HMAX = self.HMAX
        class IRILSTM(nn.Module):                      # must match the notebook exactly
            def __init__(s, n_in, hidden=64, drop=0.1):
                super().__init__()
                s.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                s.head = nn.Sequential(nn.Linear(hidden + 1, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))
            def forward(s, x, lengths, dt):
                pk = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
                _, (h, _) = s.lstm(pk)
                z = torch.cat([h[-1], (dt / HMAX).unsqueeze(1)], dim=1)
                return s.head(z).squeeze(1)
        self.lstm = IRILSTM(len(self.STEP_FEATS), int(self.cfg["lstm_hidden"]), float(self.cfg.get("lstm_drop", 0.1)))
        self.lstm.load_state_dict(torch.load(os.path.join(folder, "lstm_iri.pt"), map_location="cpu"))
        self.lstm.eval()
        self._explainer = None
        # Model A (level model, no measured current IRI) - optional files
        self.A = None
        pa = os.path.join(folder, "model_A_config.json")
        if os.path.exists(pa) and os.path.exists(os.path.join(folder, "xgb_A_no_IRI.json")):
            with open(pa, encoding="utf-8") as f:
                self.A = json.load(f)
            self.A_models = {}
            for name, fn in (("no_iri", "xgb_A_no_IRI.json"), ("iri0", "xgb_A_with_iri0.json")):
                fp = os.path.join(folder, fn)
                if os.path.exists(fp):
                    m = xgb.XGBRegressor(); m.load_model(fp); self.A_models[name] = m

    # ---- Model A (level model): works without the measured current IRI
    def A_feats(self, with_iri0):
        fs = self.A["FEATS"]
        if isinstance(fs, dict):
            fs = fs["A_with_iri0"] if with_iri0 else fs["A_no_IRI"]
        return list(fs)

    def A_frame(self, cur, dts, with_iri0):
        dts = np.asarray(dts, dtype=float)
        hum = cur.get("hum"); hum = np.nan if hum is None else hum
        d = pd.DataFrame({"age": cur["age"] + dts,
                          "esal": cur["esal"] + cur["kesal"] * dts / 1000.0,
                          "kesal": cur["kesal"], "mat": cur["mat"], "t_hot": cur["t_hot"],
                          "precip": cur["precip"], "hum": hum, "ac": cur["ac"], "base": cur["base"], "sub": cur["sub"],
                          "iri0": cur.get("iri0") if with_iri0 else np.nan})
        return d[self.A_feats(with_iri0)]

    def predict_level(self, cur, dts, with_iri0):
        m = self.A_models["iri0" if with_iri0 else "no_iri"]
        return pd.DataFrame({"horizon_years": np.asarray(dts, dtype=float),
                             "XGBoost": m.predict(self.A_frame(cur, dts, with_iri0)), "LSTM": np.nan})

    def shap_level(self, cur, dt, with_iri0):
        import xgboost as xgb
        m = self.A_models["iri0" if with_iri0 else "no_iri"]
        X = self.A_frame(cur, [dt], with_iri0)
        c = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return pd.Series(c[0, :-1], index=X.columns), float(c[0, -1])

    # one row for XGBoost
    def _xgb_frame(self, cur, dts):
        hum = cur.get("hum"); hum = np.nan if hum is None else hum
        row = dict(age=cur["age"], iri=cur["iri"], esal=cur["esal"], kesal=cur["kesal"],
                   rate=(cur["iri"] - cur["iri0"]) / max(cur["age"], 1.0), iri0=cur["iri0"], mat=cur["mat"],
                   t_hot=cur["t_hot"], precip=cur["precip"], hum=hum, ac=cur["ac"], base=cur["base"], sub=cur["sub"])
        return pd.DataFrame({**row, "dt": np.asarray(dts, dtype=float)})[self.XGB_FEATS]

    def predict(self, cur, hist=None, dts=None):
        torch = self.torch
        dts = np.asarray(dts, dtype=float)
        d_xgb = self.xgb.predict(self._xgb_frame(cur, dts))
        hum = cur.get("hum"); hum_na = hum is None
        visits = ((hist or []) + [cur])[-self.K:]
        arr, prev = [], None
        for v in visits:
            arr.append([v["age"], v["iri"], v["esal"], v.get("kesal", cur["kesal"]),
                        0.0 if prev is None else v["age"] - prev,
                        cur["iri0"], cur["mat"], cur["t_hot"], cur["precip"], self.hum_med if hum_na else hum,
                        1.0 if hum_na else 0.0, cur["ac"], cur["base"], cur["sub"]])
            prev = v["age"]
        arr = self.scaler.transform(pd.DataFrame(arr, columns=self.STEP_FEATS)).astype(np.float32)
        X = torch.zeros(len(dts), self.K, len(self.STEP_FEATS)); X[:, :len(arr)] = torch.tensor(arr)
        L = torch.full((len(dts),), len(arr), dtype=torch.long)
        with torch.no_grad():
            d_lstm = self.lstm(X, L, torch.tensor(dts, dtype=torch.float32)).numpy()
        return pd.DataFrame({"horizon_years": dts, "XGBoost": cur["iri"] + d_xgb, "LSTM": cur["iri"] + d_lstm})

    def cv_line(self, h):
        """one line with the cross-validated R2 / RMSE of each model for the horizon class of h (None if no table)"""
        if self.cv is None:
            return None
        key = "short" if h <= 2 else ("medium" if h <= 5 else "long")
        t = self.cv[self.cv["horizon"].astype(str).str.startswith(key)]
        parts = []
        for m in ("XGBoost", "LSTM", "Persistence"):
            r = t[t["model"] == m]
            if len(r):
                r = r.iloc[0]
                parts.append(f"{m} R2 = {r['R2']:.2f} (RMSE {r['RMSE']:.2f})")
        return ("Expected accuracy for " + key + "-term forecasts (5-fold cross-validation on unseen sections): "
                + ";  ".join(parts) + ".") if parts else None

    def half_width(self, dts):
        """half-width of the prediction interval for each horizon (m/km); None if no interval file"""
        if not self.interval:
            return None
        q = list(self.interval["q_by_horizon"].values())          # short, medium, long
        e = self.interval["horizon_edges"]
        dts = np.asarray(dts, dtype=float)
        idx = np.where(dts <= e[1], 0, np.where(dts <= e[2], 1, 2))
        return np.asarray(q, dtype=float)[idx]

    def shap_row(self, cur, dt):
        """Exact TreeSHAP values from XGBoost itself (pred_contribs) - same values as the shap library."""
        import xgboost as xgb
        X = self._xgb_frame(cur, [dt])
        booster = self.xgb.get_booster()
        kw = {}
        try:
            kw["iteration_range"] = (0, int(self.xgb.best_iteration) + 1)   # same trees as predict()
        except Exception:
            pass
        contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True, **kw)
        return pd.Series(contrib[0, :-1], index=self.XGB_FEATS), float(contrib[0, -1])
