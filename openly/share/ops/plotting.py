"""绘图工具模块。

提供 ``plt_settings`` 等 matplotlib 相关的工具函数与装饰器。
"""

from __future__ import annotations

from collections.abc import Callable
import matplotlib.pyplot as plt
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def plt_settings(
    rcparams: dict | None = None,
    backend: str = "Agg",
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """装饰器：临时切换 matplotlib 后端和 rc 参数后执行绘图函数。

    函数执行完毕后自动恢复到原始后端。默认使用 ``Agg`` 后端（非交互式），
    适合在无 GUI 的线程中绘图。

    也可作为上下文管理器使用：``with plt_settings({"font.size": 12}): ...``

    Args:
        rcparams: matplotlib rc 参数字典，默认为 ``{"font.size": 11}``。
        backend: 绘图后端名称，默认为 ``"Agg"``。

    Returns:
        装饰器函数。

    Example:
        >>> @plt_settings(backend="QtAgg")
        ... def plot():
        ...     plt.plot([1, 2, 3])
        ...
        >>> plot()
    """
    if rcparams is None:
        rcparams = {"font.size": 11}

    def decorator(func: Callable[P, R]) -> Callable[P, R]:

        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            original_backend = plt.get_backend()
            switch = backend.lower() != original_backend.lower()
            if switch:
                plt.close("all")
                plt.switch_backend(backend)

            try:
                with plt.rc_context(rcparams):
                    return func(*args, **kwargs)
            finally:
                if switch:
                    plt.close("all")
                    plt.switch_backend(original_backend)

        return wrapper

    return decorator
