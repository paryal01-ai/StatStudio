import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT / "packaging"))
linux_binaries, linux_datas = [], []
if sys.platform.startswith("linux"):
    from linux_runtime import stage_runtime

    linux_binaries, linux_datas = stage_runtime(ROOT / "build" / "linux-runtime")
datas = [
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "src" / "statstudio" / "resources"), "statstudio/resources"),
]
datas += linux_datas
hiddenimports = collect_submodules("statstudio") + [
    "matplotlib.backends.backend_qtagg",
    "patsy",
    "plotly",
    "pyarrow",
    "sklearn",
    "statsmodels",
    "keyring.backends",
    "openpyxl",
    "xlrd",
    "pyreadstat",
]
a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=linux_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "tests", "tkinter", "PyQt5", "PyQt6", "IPython", "qtconsole", "jupyter"],
)
pyz = PYZ(a.pure)
exe_icon = ROOT / "src" / "statstudio" / "resources" / "logo.ico"
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StatStudio",
    console=False,
    icon=str(exe_icon) if sys.platform == "win32" and exe_icon.is_file() else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    name="StatStudio",
)
