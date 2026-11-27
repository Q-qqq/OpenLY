"""OpenLY —— 基于 PySide6 + Ultralytics 的 YOLO 计算机视觉训练与标注工具。

采用 MVVM 架构，模块化设计。
"""

from __future__ import annotations

import os
import sys


def ensure_stdio() -> None:
    """无控制台打包时把 stdout/stderr 接到空设备。

    PyInstaller ``console=False`` 下 ``sys.stdout`` / ``sys.stderr`` 为 None。
    ultralytics 进度条结束时执行 ``file.write("\\n")``，file 取自 stdout，
    为 None 时验证和训练会以 AttributeError 中断。

    幂等。空设备句柄随进程退出回收，不要中途关闭。
    """
    if sys.stdout is not None and sys.stderr is not None:
        return

    sink = open(os.devnull, "w", encoding="utf-8", errors="replace")
    if sys.stdout is None:
        sys.stdout = sink
    if sys.stderr is None:
        sys.stderr = sink


ensure_stdio()
