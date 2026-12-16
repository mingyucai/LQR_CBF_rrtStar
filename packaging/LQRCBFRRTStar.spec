# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone LQR-CBF-RRT-Star.app macOS bundle."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
ICON_PATH = Path(SPECPATH) / "app_icon.icns"

hiddenimports = [
    "matplotlib.backends.backend_qtagg",
    "scipy.special._cdflib",
    "scipy.linalg.cython_blas",
    "scipy.linalg.cython_lapack",
] + collect_submodules("sklearn.neighbors")

excludes = [
    "tkinter",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "pytest",
    "IPython",
]

a = Analysis(
    [str(Path(SPECPATH) / "launch_app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LQR-CBF-RRT-Star",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="LQR-CBF-RRT-Star",
)

app = BUNDLE(
    coll,
    name="LQR-CBF-RRT-Star.app",
    icon=str(ICON_PATH) if ICON_PATH.exists() else None,
    bundle_identifier="com.lqrcbfrrtstar.studio",
    info_plist={
        "CFBundleName": "LQR-CBF-RRT* Studio",
        "CFBundleDisplayName": "LQR-CBF-RRT* Studio",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "1.0.0",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "12.0",
    },
)
