"""应用日志模块 —— 线程安全的文件日志记录器。

从 ``APP.Utils.logger.APPLogger`` 迁移，移除了对全局 ``PROJ_SETTINGS`` 的依赖。
"""

from __future__ import annotations

import datetime
import threading
import traceback
from pathlib import Path
from typing import Any


class AppLogger:
    """线程安全的文件日志记录器。

    日志输出目录通过构造函数显式注入，不依赖全局设置。

    Args:
        log_path: 日志文件路径。如果是相对路径，相对于当前工作目录。
    """

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self._lock = threading.Lock()

    def log_error(self, error_msg: str, exc_info: Any = None) -> None:
        """记录错误信息和可选的异常回溯到日志文件。

        Args:
            error_msg: 错误描述信息。
            exc_info: 可选。可以是 ``Exception`` 实例或 ``sys.exc_info()`` 元组。
        """
        if not self.log_path.parent.exists():
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.touch()

        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_lines = [f"[{now}] : {error_msg}\n"]

        if exc_info is not None:
            if isinstance(exc_info, BaseException):
                tb = "".join(
                    traceback.format_exception(
                        type(exc_info), exc_info, exc_info.__traceback__
                    )
                )
            else:
                tb = "".join(traceback.format_exception(*exc_info))
            log_lines.append(tb)

        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.writelines(log_lines)
