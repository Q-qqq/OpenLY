"""进度条动画特效模块。"""

from __future__ import annotations

import math

from PySide6.QtCore import QVariantAnimation
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGraphicsDropShadowEffect, QProgressBar


def init_progress_effect(progress_bar: QProgressBar) -> None:
    """为进度条添加量子隧穿光晕动画。

    Args:
        progress_bar: 目标 QProgressBar 控件。
    """
    holo_glow = QGraphicsDropShadowEffect()
    holo_glow.setBlurRadius(30)
    holo_glow.setColor(QColor(61, 122, 254, 80))

    ripple_anim = QVariantAnimation()
    ripple_anim.setDuration(1500)
    ripple_anim.setStartValue(0)
    ripple_anim.setEndValue(360)
    ripple_anim.valueChanged.connect(
        lambda val: holo_glow.setOffset(val / 36, math.sin(math.radians(val)) * 5)
    )

    progress_bar.setGraphicsEffect(holo_glow)
    ripple_anim.setLoopCount(-1)
    ripple_anim.start()
