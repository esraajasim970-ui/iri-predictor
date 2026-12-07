"""Convert the pickled scikit-learn StandardScaler of the LSTM into a plain JSON file.

Usage: python tools/convert_scaler.py [models_folder]
Reads <models_folder>/lstm_scaler.pkl and writes <models_folder>/lstm_scaler.json.
"""
import json
import os
import sys

import joblib


def main(folder):
    scaler = joblib.load(os.path.join(folder, "lstm_scaler.pkl"))
    if not (getattr(scaler, "with_mean", True) and getattr(scaler, "with_std", True)):
        raise SystemExit("Only a StandardScaler with centring and scaling is supported.")
    payload = {
        "type": "StandardScaler",
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "n_features": int(scaler.n_features_in_),
    }
    out = os.path.join(folder, "lstm_scaler.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
