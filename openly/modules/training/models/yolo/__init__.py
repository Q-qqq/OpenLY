"""YOLO 模型训练器。

目录：
- ``model.py`` — ``YoloModel`` 编排入口
- ``mixins/`` — 钩子 / 回调 / 参数 / 预测 I/O
- ``slice_detect.py`` / ``slice_segment.py`` — 在线切片引擎
- ``taskmodels/`` — detect / classify / segment / pose / obb / semantic
- ``ultralytics/`` — vendored 训练引擎
"""

from __future__ import annotations

import sys
from pathlib import Path

# vendored ultralytics 内部使用 ``from ultralytics.xxx`` 绝对导入，
# 开发时必须在加载该包之前把其所在目录加入 sys.path。
# 放在本文件（父包）而非 ultralytics/__init__.py，避免改动第三方源码。
# 打包后 ultralytics 已是顶层模块。再把本目录插到 sys.path 最前，
# PyInstaller 会把 ``import ultralytics`` 映射到
# ``openly.modules.training.models.yolo.ultralytics``，
# 子模块（如 ``ultralytics.utils.git``）对不上，程序无法启动。
if not getattr(sys, "frozen", False):
    _vendored_parent = str(Path(__file__).resolve().parent)
    if _vendored_parent not in sys.path:
        sys.path.insert(0, _vendored_parent)

from openly.modules.training.models.yolo.model import YoloModel
from openly.modules.training.models.yolo.taskmodels import (
    YoloClassify,
    YoloDetect,
    YoloKeypoints,
    YoloOBB,
    YoloSegment,
    YoloSemantic,
    YoloYoloe,
)

__all__ = [
    "YoloModel",
    "YoloDetect",
    "YoloClassify",
    "YoloSegment",
    "YoloYoloe",
    "YoloKeypoints",
    "YoloOBB",
    "YoloSemantic",
]
