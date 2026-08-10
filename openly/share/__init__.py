"""OpenLY 共享数据与工具模块。

包含数据模型、枚举、文件 I/O 及日志记录器等跨模块共享的基础设施。

``import openly.share`` 时自动配置 FileHandler + SignalLogHandler，
日志按日期写入 ``ROOT/logs/app_YYYY-MM-DD.log`` 并通过
``signal_log_handler.log_emitted`` 信号桥接到 UI。
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

# 项目根目录（share/__init__.py → share/ → openly/ → OpenLY-pro/）
ROOT = Path(__file__).resolve().parents[2]
__version__ = "洛业LY"

# ── 支持的图像格式 ──────────────────────────────────────
IMG_FORMATS = frozenset({
    "avif", "bmp", "dng", "heic", "heif",
    "jp2", "jpeg", "jpg", "mpo", "png",
    "tif", "tiff", "webp",
})

LOGGER = logging.getLogger(__name__)
_file_handler: logging.FileHandler | None = None


# ═══════════════════════════════════════════════════════
# SignalLogHandler
# ═══════════════════════════════════════════════════════

class SignalLogHandler(QObject, logging.Handler):
    """将日志记录转换为 Qt 信号的 Handler。

    实例化后添加到 logger，每次日志调用都会发射 ``log_emitted`` 信号。
    模块级已预创建 ``signal_log_handler``，可直接连接其信号到 UI 槽函数。
    """

    log_emitted = Signal(str, str, str)
    """日志信号 (level: str, message: str, timestamp: str)。"""

    def handle(self, record: logging.LogRecord) -> None:
        """将 LogRecord 转换为信号发射。

        覆写 ``logging.Handler.handle`` 而非 ``emit``，以避免与
        ``QObject.emit()`` 发生方法名冲突。
        """
        msg = self.format(record)
        ts = self.formatter.formatTime(record, self.formatter.datefmt) if self.formatter else ""
        self.log_emitted.emit(record.levelname, msg, ts)


# ═══════════════════════════════════════════════════════
# 模块级默认配置
# ═══════════════════════════════════════════════════════

_DEFAULT_FMT = logging.Formatter(
    "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

signal_log_handler = SignalLogHandler()
signal_log_handler.setLevel(logging.NOTSET)  # 不设级别限制，由 logger 级别控制
signal_log_handler.setFormatter(_DEFAULT_FMT)
LOGGER.addHandler(signal_log_handler)
LOGGER.setLevel(logging.DEBUG)


# ═══════════════════════════════════════════════════════
# 配置函数
# ═══════════════════════════════════════════════════════

def setup_logging(
    log_path: str | Path | None = None,
    *,
    level: int = logging.DEBUG,
) -> None:
    """重新配置文件日志路径或级别。

    import 时已用默认路径 ``ROOT/logs/app_YYYY-MM-DD.log`` 自动配置，
    仅需在要切换路径时调用。

    Args:
        log_path: 日志文件路径，默认 ``ROOT/logs/app_YYYY-MM-DD.log``。
        level: 日志级别，默认为 ``logging.INFO``。
    """
    global _file_handler

    log_path = Path(log_path) if log_path else ROOT / "logs" / f"app_{datetime.now():%Y-%m-%d}.log"

    # 移除旧文件 handler
    if _file_handler is not None:
        LOGGER.removeHandler(_file_handler)
        _file_handler.close()

    log_path.parent.mkdir(parents=True, exist_ok=True)

    _file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
    _file_handler.setLevel(level)
    _file_handler.setFormatter(_DEFAULT_FMT)
    LOGGER.addHandler(_file_handler)

    if level < LOGGER.level:
        LOGGER.setLevel(level)


# ═══════════════════════════════════════════════════════
# import 时自动启用默认配置
# ═══════════════════════════════════════════════════════

setup_logging()

# 桥接 ultralytics LOGGER → 同一个 SignalLogHandler
# 注意：signal_log_handler 是共享实例，不会导致重复输出。
# "ultralytics" 与 "openly.share" 是平级 logger，各自独立处理日志。
try:
    _ul_logger = logging.getLogger("ultralytics")
    _ul_logger.propagate = False  # 阻止上传到 root，防止 root handler 导致重复
    _ul_logger.addHandler(signal_log_handler)
except Exception:
    pass


# ═══════════════════════════════════════════════════════
# ERROR 及以上级别自动弹窗
# ═══════════════════════════════════════════════════════

_error_popup_enabled = False


def enable_error_popups() -> None:
    """启用 ERROR 及以上级别的自动弹窗提示。

    监听 ``signal_log_handler.log_emitted``，对 ERROR 和 CRITICAL
    级别的日志自动弹出 ``MessageDialog.critical``。

    应在 QApplication 创建后调用（如 ``OpenLYApplication.initialize()`` 中）。
    相同消息 3 秒内不重复弹窗，防止日志刷屏导致弹窗风暴。
    """
    global _error_popup_enabled

    if _error_popup_enabled:
        return
    _error_popup_enabled = True

    _last: dict[str, float] = {}  # message → last_popup_time

    def _on_log(level: str, message: str, _timestamp: str) -> None:
        if level not in ("ERROR", "CRITICAL"):
            return

        import time
        now = time.monotonic()

        # 去重：相同消息 3 秒内不重复弹窗
        last = _last.get(message, 0.0)
        if now - last < 3.0:
            return
        _last[message] = now

        # 限制缓存大小，防止内存泄漏
        if len(_last) > 100:
            # 清理超过 60 秒的旧记录
            stale = [m for m, t in _last.items() if now - t > 60.0]
            for m in stale:
                del _last[m]

        # 延迟导入，避免循环依赖
        from openly.ui.framework.dialogs import MessageDialog
        from PySide6.QtWidgets import QApplication

        parent = QApplication.activeWindow()
        title = "严重错误" if level == "CRITICAL" else "错误"
        MessageDialog.critical(parent, title, message)

    signal_log_handler.log_emitted.connect(_on_log)


# ═══════════════════════════════════════════════════════
# 线程池工具
# ═══════════════════════════════════════════════════════

def _run_in_thread(func, *args, thread_name: str | None = None):
    """在线程池中执行阻塞函数，返回可 await 的 Future。

    使用 asyncio 默认线程池，不额外管理 executor。
    需要通过 ``thread_name`` 区分线程时传入，执行期间临时改名，完成后恢复。

    Args:
        func: 要在线程中执行的阻塞函数。
        *args: 传递给 func 的位置参数。
        thread_name: 线程名称，用于调试。为 None 时使用默认池线程名。

    Returns:
        可 await 的 asyncio.Future。
    """
    if thread_name is not None:
        def _wrapper():
            current = threading.current_thread()
            old_name = current.name
            current.name = thread_name
            try:
                return func(*args)
            finally:
                current.name = old_name

        target = _wrapper
    else:
        target = lambda: func(*args)  # noqa: E731

    loop = asyncio.get_event_loop()
    return loop.run_in_executor(None, target)