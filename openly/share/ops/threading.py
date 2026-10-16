"""线程工具模块。

提供 ``@threaded`` 装饰器等线程相关的工具函数。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

F = TypeVar("F", bound=Callable)


def threaded(func: F) -> F:
    """装饰器：让函数默认在新线程中运行。

    被装饰的函数默认在 daemon 线程中执行，返回 ``threading.Thread`` 对象。
    调用时传入 ``threaded=False`` 可强制在当前线程同步执行。

    Args:
        func: 要在线程中执行的函数。

    Returns:
        装饰后的函数。调用时返回 ``threading.Thread``（异步）或函数返回值（同步）。

    Example:
        >>> @threaded
        ... def heavy_task(data: str) -> None:
        ...     process(data)
        ...
        >>> t = heavy_task("test")  # 在新线程中执行
        >>> t.join()
        >>> heavy_task("test", threaded=False)  # 同步执行
    """

    def wrapper(*args, **kwargs):
        if kwargs.pop("threaded", True):
            def _target() -> None:
                try:
                    func(*args, **kwargs)
                except Exception:
                    # 后台线程异常不会冒泡到 Qt 主循环，必须在此落盘
                    from openly.share import LOGGER
                    LOGGER.exception(
                        f"后台线程异常 func={getattr(func, '__qualname__', func.__name__)}"
                    )

            thread = threading.Thread(target=_target, daemon=True)
            thread.start()
            return thread
        else:
            return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
