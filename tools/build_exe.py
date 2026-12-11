# -*- coding: utf-8 -*-
"""Package the application as a Windows program (PyInstaller, one folder).

Usage (from the repository root):  python tools/build_exe.py
Requires: pip install pyinstaller

Result: dist/IRI_Predictor_v13_1/IRI_Predictor_v13_1.exe with the models folder and the data files the program reads at run time.
The build writes only to build/ and dist/ and to a spec file in the repository root.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(ROOT)
NAME = "IRI_Predictor_v13_1"
ENTRY = "run_app.py"
MODELS = "models"
RUNTIME_FILES = ["app_icon.ico", "app_icon.png", "iraq_climate_presets.csv"]
OPTIONAL_FROM_PARENT = ["Iraq_calibration_data.xlsx", "effects_evidence.csv", "shap_dependence_bands.csv", "additive_curve_agreement.csv",
                        "within_section_effects.csv", "growth_by_age_traffic.csv", "cycle_slopes.csv"]
EXCLUDES = ["PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "IPython", "jupyter", "notebook", "nbformat", "zmq",
            "pytest", "sphinx", "tensorboard", "black", "tkinter.test"]
HOOK_TEXT = """# Replacement hook for torch: keeps torch's own .py files (read at run time) and leaves out tests and C++ headers.
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = collect_data_files("torch", include_py_files=True, excludes=["**/test/**", "**/include/**"])
binaries = collect_dynamic_libs("torch")
hiddenimports = ["torch._C", "torch.nn", "torch.nn.functional", "torch.nn.utils", "torch.nn.utils.rnn",
                 "torch.nn.modules", "torch.optim", "torch.utils", "torch.utils.data"]
"""


def main():
    os.chdir(ROOT)
    hook = os.path.join("myhooks", "hook-torch.py")
    if not os.path.exists(hook):
        os.makedirs("myhooks", exist_ok=True)
        with open(hook, "w", encoding="utf-8") as fh:
            fh.write(HOOK_TEXT)
    for need in (ENTRY, MODELS, "app_icon.ico", "app_icon.png"):
        if not os.path.exists(need):
            sys.exit("Missing: " + need)
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        sys.exit("PyInstaller is not installed (pip install pyinstaller).")
    cmd = [sys.executable, "-m", "PyInstaller", ENTRY, "--noconfirm", "--clean", "--onedir", "--windowed", "--name", NAME,
           "--icon", "app_icon.ico", "--paths", "src", "--additional-hooks-dir", "myhooks",
           "--collect-data", "xgboost", "--collect-binaries", "xgboost", "--exclude-module", "xgboost.testing",
           "--collect-submodules", "sklearn", "--collect-submodules", "iri_predictor",
           *[a for m in EXCLUDES for a in ("--exclude-module", m)],
           "--hidden-import", "sklearn.preprocessing", "--hidden-import", "mpl_toolkits.mplot3d",
           "--hidden-import", "openpyxl", "--hidden-import", "joblib",
           "--hidden-import", "matplotlib.backends.backend_pdf", "--hidden-import", "matplotlib.backends.backend_agg",
           "--hidden-import", "matplotlib.backends.backend_tkagg", "--hidden-import", "docx"]
    print(" ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
        sys.exit("PyInstaller failed; see the messages above.")
    out = os.path.join(ROOT, "dist", NAME)
    shutil.copytree(os.path.join(ROOT, MODELS), os.path.join(out, MODELS), dirs_exist_ok=True)
    for f in RUNTIME_FILES:
        shutil.copy2(os.path.join(ROOT, f), os.path.join(out, f))
        print("copied", f)
    for f in OPTIONAL_FROM_PARENT:
        for base in (ROOT, PARENT):
            p = os.path.join(base, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(out, f))
                print("copied", f)
                break
        else:
            print("not found (skipped):", f)
    print("Done:", os.path.join(out, NAME + ".exe"))


if __name__ == "__main__":
    main()
