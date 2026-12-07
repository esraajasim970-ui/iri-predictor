"""What-if curves used by the Learn tab."""
import numpy as np

def whatif_base(P, keys=None):
    """typical section = median of the LTPP training range; esal is annual x age like in the Forecast tab"""
    def med(k, fb):
        try:
            return float(P.ranges[k][1])
        except Exception:
            return fb
    cur = dict(age=med("age", 5.0), iri=med("iri", 1.3), iri0=med("iri0", 1.0), kesal=med("kesal", 100.0), mat=med("mat", 12.0),
               t_hot=med("t_hot", 25.0), precip=med("precip", 800.0), ac=med("ac", 150.0), base=med("base", 250.0), sub=med("sub", 100.0))
    try:
        cur["hum"] = float(P.ranges["hum"][1])
    except Exception:
        cur["hum"] = None
    cur["esal"] = cur["kesal"] * cur["age"] / 1000.0
    return cur

def whatif_curve(P, cur, key, xs, horizon):
    """forecast IRI of the main XGBoost model; vary one factor (or the horizon) and keep the others"""
    xs = np.asarray(xs, dtype=float)
    if key == "time":
        d = P.xgb.predict(P._xgb_frame(cur, xs))
        return cur["iri"] + d
    out = []
    for v in xs:
        c = dict(cur); c[key] = float(v)
        if key == "kesal":
            c["esal"] = c["kesal"] * c["age"] / 1000.0
        d = P.xgb.predict(P._xgb_frame(c, [float(horizon)]))
        out.append(c["iri"] + float(d[0]))
    return np.array(out)

def learn_range(P, key, fb):
    try:
        lo, _m, hi = P.ranges[key]
        return float(lo), float(hi)
    except Exception:
        return fb
