"""QSS 样式表加载模块。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication


def load_qss_style_sheet(
    app: QApplication,
    style_name: str,
    app_root: str | Path,
) -> None:
    """加载 QSS 样式表并应用到应用程序。

    Args:
        app: QApplication 实例。
        style_name: 样式名称（如 "technology"、"cute"）。
        app_root: 应用根目录路径。
    """
    style_path = Path(app_root) / "resources" / "styles" / f"{style_name}.qss"
    with open(style_path, encoding="utf-8") as f:
        qss = f.read()
    app.setStyleSheet(qss)
