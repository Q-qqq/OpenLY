"""装饰器工具模块 —— 纯 Python 工具装饰器。

Qt 感知的去抖装饰器参见 ``openly.ui.commons.debounce_qt``。
"""

from __future__ import annotations

import time
from functools import wraps
from threading import Lock
from typing import Any, Callable


def debounce(wait_ms: int) -> Callable:
    """纯 Python 去抖装饰器（线程安全，非 Qt）。

    在 ``wait_ms`` 毫秒内只允许函数执行一次。后续调用会重置计时器。
    适用于非 GUI 线程的去抖场景。

    Args:
        wait_ms: 去抖等待时间（毫秒）。

    Returns:
        装饰后的函数。

    Note:
        此版本使用 ``time.monotonic`` 而非 ``QTimer``，
        不依赖任何 GUI 框架。用于 GUI 控件的去抖请使用
        ``openly.ui.commons.debounce_qt``。
    """

    def decorator(func: Callable) -> Callable:
        last_call: float = 0.0
        lock = Lock()

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> None:
            nonlocal last_call
            now = time.monotonic()
            with lock:
                elapsed_ms = (now - last_call) * 1000
                if elapsed_ms >= wait_ms:
                    last_call = now
                    func(*args, **kwargs)

        return wrapper

    return decorator
