# -*- mode: python ; coding: utf-8 -*-
"""OpenLY PyInstaller 打包配置。

源码在 ``openly`` 包内。ultralytics 内置于
``openly/modules/training/models/yolo/ultralytics``，运行时通过
把该目录加入 ``sys.path`` 后执行 ``import ultralytics``。
分析阶段必须优先使用这份源码，避免扫到环境里另外安装的同名包，
或因为旧的 ``APP/``、根目录 ``ultralytics/`` 不存在而中断。
"""
import os
import sys
from pathlib import Path

# 分析阶段导入内置 ultralytics 时，禁止它自动 pip 安装可选依赖
os.environ["YOLO_AUTOINSTALL"] = "false"

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve()
VENDORED_YOLO = ROOT / "openly" / "modules" / "training" / "models" / "yolo"

# ── Windows 版本资源（版本号唯一来源：openly/share/version.py）──
# 生成 installer/version_info.txt，安装包再从 exe 读取版本。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gen_version_info import write_version_info  # noqa: E402

VERSION_FILE = write_version_info(ROOT / "installer" / "version_info.txt")

if not (VENDORED_YOLO / "ultralytics").is_dir():
    raise SystemExit(f"找不到内置 ultralytics: {VENDORED_YOLO / 'ultralytics'}")

# collect_all 走 sys.path，必须先于任何 ultralytics 导入插入
if str(VENDORED_YOLO) not in sys.path:
    sys.path.insert(0, str(VENDORED_YOLO))

import ultralytics

_ultra_root = Path(ultralytics.__file__).resolve().parent
_expected_root = (VENDORED_YOLO / "ultralytics").resolve()
if _ultra_root != _expected_root:
    raise SystemExit(
        f"解析到的 ultralytics 不是内置副本: {_ultra_root}，期望 {_expected_root}"
    )

datas = [(str(ROOT / "resources"), "resources")]
weights_dir = ROOT / "weights"
if weights_dir.is_dir():
    datas.append((str(weights_dir), "weights"))

# 程序图标：resources/images/logo.png。
# Windows 上 exe 图标必须是 .ico，但 PyInstaller 在安装了 Pillow 时会
# 自动把 PNG 转成多尺寸 ICO（16/24/32/48/64/128/256）再嵌入 exe。
ICON = ROOT / "resources" / "images" / "logo.png"
if not ICON.is_file():
    raise SystemExit(f"找不到程序图标: {ICON}")

ultra_datas, binaries, hiddenimports = collect_all("ultralytics")
datas += [
    item for item in ultra_datas
    if "__pycache__" not in item[0] and not item[0].endswith(".pyc")
]
# 源码里也有 ``from openly...yolo.ultralytics`` 这条导入。
# 这条路径的 __file__ 落在嵌套目录，cfg/assets 必须在旁边，否则启动时读不到 default.yaml。
_nested_ultra = "openly/modules/training/models/yolo"
datas += [
    (src, f"{_nested_ultra}/{dest.replace(chr(92), '/')}")
    for src, dest in ultra_datas
    if "__pycache__" not in src
    and not src.endswith(".pyc")
    and dest.replace("\\", "/").startswith("ultralytics")
]

# importlib 懒加载，静态分析扫不到
hiddenimports += [
    "qasync",
    "yaml",
    "PySide6.QtSvg",
    "openly.shell.application",
    "openly.shell.views.main_window_view",
    "openly.shell.views.start_dialog",
    "openly.shell.viewmodels.main_window_vm",
    "openly.shell.viewmodels.menu_vm",
    "openly.shell.contracts.app_settings",
    "openly.shell.contracts.project_settings",
    "openly.modules.experiments.contracts.experiment_settings",
]

a = Analysis(
    [str(ROOT / "OpenLY.py")],
    pathex=[str(ROOT), str(VENDORED_YOLO)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OpenLY",
    icon=str(ICON),
    version=str(VERSION_FILE),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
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
    upx=True,
    upx_exclude=[],
    name="OpenLY",
)
