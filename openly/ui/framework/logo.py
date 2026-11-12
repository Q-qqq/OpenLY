"""标题栏 Logo 加载。

直接使用 ``resources/images/logo.png`` 原图，缩放到标题栏尺寸。
更换 Logo 时只替换该文件。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel

from openly.share import LOGGER, ROOT

LOGO_PATH = ROOT / "resources" / "images" / "logo.png"
LOGO_SIDE_WINDOW = 32
LOGO_SIDE_DIALOG = 24


def apply_logo(label: QLabel, side: int, path: str | Path | None = None) -> None:
    """把 Logo 原图放进标题栏标签。

    Args:
        label: 左上角的 Logo 标签。
        side: 逻辑像素边长。
        path: 图片路径，缺省为 ``resources/images/logo.png``。
    """
    label.setFixedSize(QSize(side, side))
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setScaledContents(False)
    label.setText("")
    pixmap = load_logo_pixmap(side, path)
    if not pixmap.isNull():
        label.setPixmap(pixmap)


def load_logo_pixmap(side: int, path: str | Path | None = None) -> QPixmap:
    """读取 Logo 原图并缩放到标题栏尺寸。

    Args:
        side: 逻辑像素边长。
        path: 图片路径，缺省为 ``resources/images/logo.png``。

    Returns:
        缩放后的原图。文件缺失或无法解码时返回空图。
    """
    logo_path = Path(path) if path else LOGO_PATH
    pixmap = QPixmap(str(logo_path))
    if pixmap.isNull():
        LOGGER.warning(f"Logo 文件不存在 path={logo_path}")
        return QPixmap()

    dpr = _device_pixel_ratio()
    pixel_side = max(1, int(round(side * dpr)))
    scaled = pixmap.scaled(
        pixel_side,
        pixel_side,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(dpr)
    return scaled


def _device_pixel_ratio() -> float:
    """当前主屏的设备像素比，没有屏幕时按 1。"""
    screen = QApplication.primaryScreen() if QApplication.instance() else None
    if screen is None:
        return 1.0
    return float(screen.devicePixelRatio() or 1.0)
