# -*- mode: python ; coding: utf-8 -*-
# PyInstaller Spec file for DupeClean (GPU-Powered Duplicate Finder & File Toolkit)

import os
from pathlib import Path

block_cipher = None

# Hidden imports required by dynamic loaders
import importlib.util as _ilu

hiddenimports = [
    'torch',
    'xxhash',
    'send2trash',
    'PySide6',
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'PIL',
    'PIL.Image',
    'PIL.ImageOps',
    'sqlite3',
]
if _ilu.find_spec('pillow_heif') is not None:
    hiddenimports.append('pillow_heif')

# Data files
datas = [
    ('assets/icon.ico', 'assets'),
]
if Path('models/dinov2_vits14_fp16.pt').is_file():
    datas.append(('models/dinov2_vits14_fp16.pt', 'models'))

binaries = []

a = Analysis(
    ['main.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
    # PyTorch lives only as files in lib/torch (not also inside DupeClean.exe), so the exe works with either
    # components pack (CUDA or CPU) that the on-demand installer drops in lib/torch.
    module_collection_mode={'torch': 'py'},
)

# CUDA libraries DupeClean never calls. torch_cuda.dll does not import them and PyTorch on Windows only
# preloads the DLLs present in torch/lib, so leaving them out is safe. Measured: identical image groups
# and bit-identical image/video embeddings with and without them (RTX GPU). Saves ~475 MB unpacked.
UNUSED_TORCH_DLLS = {
    'curand64_10.dll',       # random numbers on the GPU (PyTorch uses its own generator)
    'cusolvermg64_11.dll',   # multi-GPU linear algebra solvers
    'cufftw64_11.dll',       # FFTW-compatible FFT wrapper
    'cudnn_adv64_9.dll',     # cuDNN RNN / legacy multi-head attention (DINOv2 uses PyTorch SDPA)
}
a.binaries = [b for b in a.binaries if os.path.basename(b[0]).lower() not in UNUSED_TORCH_DLLS]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='DupeClean',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # NEVER use UPX on CUDA binaries (corrupts large DLLs)
    console=False,  # Windowed GUI application (no console popup)
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='assets/icon.ico',
    contents_directory='lib',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='DupeClean',
)
