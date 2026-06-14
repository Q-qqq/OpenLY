"""QSS 样式表加载模块。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication

from openly.core.settings import AppSettings


def load_qss_style_sheet(
    app: QApplication,
    app_settings: AppSettings,
    app_root: str | Path,
) -> None:
    """加载 QSS 样式表并应用到应用程序。

    Args:
        app: QApplication 实例。
        app_settings: 应用设置（读取 style 字段确定样式名）。
        app_root: 应用根目录路径。
    """
    style_name = app_settings.style
    style_path = Path(app_root) / "APP" / "resources" / "styles" / f"{style_name}.qss"
    with open(style_path, encoding="utf-8") as f:
        qss = f.read()
    app.setStyleSheet(qss)
