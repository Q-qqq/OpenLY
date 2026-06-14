"""Qt 感知的去抖装饰器模块。

使用 ``QTimer`` 实现 GUI 事件的去抖。
纯 Python 版本请参见 ``openly.foundation.decorators.debounce``。
"""

from __future__ import annotations

from functools import wraps
from typing import Any, Callable

from PySide6.QtCore import QTimer


def debounce(delay_ms: int) -> Callable:
    """Qt QTimer 去抖装饰器。

    在 ``delay_ms`` 毫秒内只允许函数执行一次。
    适用于 GUI 控件事件（如搜索框输入）。

    Args:
        delay_ms: 去抖等待时间（毫秒）。

    Returns:
        装饰后的函数。
    """

    def decorator(func: Callable) -> Callable:
        timer = QTimer()
        timer.setSingleShot(True)

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> None:
            timer.start(delay_ms)
            # 保存最新参数（闭包）
            wrapper._args = args  # type: ignore[attr-defined]
            wrapper._kwargs = kwargs  # type: ignore[attr-defined]

        timer.timeout.connect(lambda: func(*wrapper._args, **wrapper._kwargs))  # type: ignore[attr-defined]
        return wrapper

    return decorator
