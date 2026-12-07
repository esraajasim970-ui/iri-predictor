# Replacement hook for torch: keeps torch's own .py files (read at run time) and leaves out tests and C++ headers.
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = collect_data_files("torch", include_py_files=True, excludes=["**/test/**", "**/include/**"])
binaries = collect_dynamic_libs("torch")
hiddenimports = ["torch._C", "torch.nn", "torch.nn.functional", "torch.nn.utils", "torch.nn.utils.rnn",
                 "torch.nn.modules", "torch.optim", "torch.utils", "torch.utils.data"]
