"""OpenLY 日志模块。

提供自定义 Logger、SignalLogHandler、日志文件配置及错误弹窗支持。

``import openly.share`` 时自动通过 ``__init__.py`` 导入本模块并完成
FileHandler + SignalLogHandler 的初始化配置。
"""

from __future__ import annotations

from datetime import datetime
import logging
import re
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal

# ═══════════════════════════════════════════════════════
# 自定义 Logger
# ═══════════════════════════════════════════════════════

class LYLogger(logging.Logger):
    """自定义 Logger，支持 ``show_popups`` 参数。

    在标准 logging.Logger 的基础上为 info / warning / error /
    exception / critical 方法增加 ``show_popups`` 关键字参数：

    - ``show_popups=True``：强制弹窗（不限级别）
    - ``show_popups=False``：禁止弹窗（即使 ERROR/CRITICAL 也不弹）
    - 不传（默认 None）：由 ``enable_error_popups()`` 的默认规则决定

    ``show_popups`` 通过 LogRecord 的 ``extra`` 字典传递到 Handler，
    ``SignalLogHandler.handle()`` 读取后随信号发出。
    """

    def _log(
        self,
        level: int,
        msg: object,
        args: tuple[object, ...],
        exc_info: object = None,
        extra: dict[str, object] | None = None,
        stack_info: bool = False,
        stacklevel: int = 1,
        show_popups: bool | None = None,
    ) -> None:
        if extra is None:
            extra = {}
        extra["show_popups"] = show_popups
        super()._log(level, msg, args, exc_info, extra, stack_info, stacklevel)


# 不调用 setLoggerClass —— 全局设置会影响 ultralytics 等第三方库。
# 改为仅创建 LOGGER 实例时使用 LYLogger，创建后恢复默认类。


# ═══════════════════════════════════════════════════════
# SignalLogHandler
# ═══════════════════════════════════════════════════════

class SignalLogHandler(QObject, logging.Handler):
    """将日志记录转换为 Qt 信号的 Handler。

    实例化后添加到 logger，每次日志调用都会发射 ``log_emitted`` 信号。
    模块级已预创建 ``signal_log_handler``，可直接连接其信号到 UI 槽函数。
    """

    # 第四个参数 show_popups: True=强制弹窗, False=禁止弹窗, None=默认规则
    log_emitted = Signal(str, str, str, object)
    """日志信号 (level: str, message: str, timestamp: str, show_popups: bool | None)。"""

    def handle(self, record: logging.LogRecord) -> None:
        """将 LogRecord 转换为信号发射。

        覆写 ``logging.Handler.handle`` 而非 ``emit``，以避免与
        ``QObject.emit()`` 发生方法名冲突。
        """
        msg = self.format(record)
        ts = self.formatter.formatTime(record, self.formatter.datefmt) if self.formatter else ""
        show_popups = getattr(record, "show_popups", None)
        self.log_emitted.emit(record.levelname, msg, ts, show_popups)


# ═══════════════════════════════════════════════════════
# 模块级默认配置
# ═══════════════════════════════════════════════════════

_DEFAULT_FMT = logging.Formatter(
    "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# 使用 "openly.share" 作为 logger 名称，保持与旧代码兼容：
# - 子模块 logger (openly.share.xxx) 向上传播到此 logger
# - import openly.share 时 LOGGER 即为配置好的实例
# - 仅临时设置 LYLogger 为默认类，创建 LOGGER 后立即恢复，
#   避免影响 ultralytics 等第三方库的 logger 行为
logging.setLoggerClass(LYLogger)
LOGGER = logging.getLogger("openly.share")
logging.setLoggerClass(logging.Logger)  # 恢复为标准 Logger，不影响第三方库

_file_handler: logging.FileHandler | None = None

signal_log_handler = SignalLogHandler()
signal_log_handler.setLevel(logging.NOTSET)  # 不设级别限制，由 logger 级别控制
signal_log_handler.setFormatter(_DEFAULT_FMT)
LOGGER.addHandler(signal_log_handler)
LOGGER.setLevel(logging.DEBUG)


# ═══════════════════════════════════════════════════════
# 配置函数
# ═══════════════════════════════════════════════════════

# 项目根目录（share/logging_.py → share/ → openly/ → OpenLY-pro/）
# 不通过 openly.share 导入 ROOT，避免循环依赖
_LOG_ROOT = Path(__file__).resolve().parents[2]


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
        level: 日志级别，默认为 ``logging.DEBUG``。
    """
    global _file_handler

    log_path = Path(log_path) if log_path else _LOG_ROOT / "logs" / f"app_{datetime.now():%Y-%m-%d}.log"

    # 移除旧文件 handler（openly.share 与 ultralytics 各挂一份同一实例）
    if _file_handler is not None:
        LOGGER.removeHandler(_file_handler)
        logging.getLogger("ultralytics").removeHandler(_file_handler)
        _file_handler.close()

    log_path.parent.mkdir(parents=True, exist_ok=True)

    _file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
    _file_handler.setLevel(level)
    _file_handler.setFormatter(_DEFAULT_FMT)
    LOGGER.addHandler(_file_handler)
    _attach_ultralytics_logger()

    if level < LOGGER.level:
        LOGGER.setLevel(level)


def _attach_ultralytics_logger() -> None:
    """把界面信号和文件 handler 挂到 ultralytics logger。

    ``ultralytics`` 与 ``openly.share`` 是平级 logger，且 ``propagate=False``，
    日志不会进入 ``openly.share`` 的 FileHandler，必须单独挂载。
    ``set_logging`` 只按名字移除自己的 StreamHandler，不会卸掉这里挂上的 handler。
    """
    ul = logging.getLogger("ultralytics")
    ul.propagate = False
    # 未配置时继承 root 的 WARNING，INFO 训练日志会被丢掉
    if ul.level == logging.NOTSET or ul.level > logging.INFO:
        ul.setLevel(logging.INFO)
    if signal_log_handler not in ul.handlers:
        ul.addHandler(signal_log_handler)
    if _file_handler is not None and _file_handler not in ul.handlers:
        ul.addHandler(_file_handler)


# ═══════════════════════════════════════════════════════
# import 时自动启用默认配置
# ═══════════════════════════════════════════════════════

setup_logging()

# ═══════════════════════════════════════════════════════
# TQDM 进度条捕获 —— 将训练进度条输出桥接到日志系统
# ═══════════════════════════════════════════════════════

# 匹配 ANSI 终端控制序列（CSI 序列）
_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')

_tqdm_patched = False
_tqdm_orig_init = None


class _TQDMLogStream:
    """TQDM 输出流包装器，截获进度条渲染并发射为 METRIC 日志信号。

    TQDM 通过 ``self.file.write()`` 写入 ``\r\033[K{progress_str}``，
    本包装器剥离 ANSI 转义序列和回车符，提取干净的进度行文本，
    同时透传到原始流（终端不受影响）。
    """

    def __init__(self, original_stream) -> None:
        self._orig = original_stream
        self._last = ""
        self._live = False

    def write(self, s: str) -> None:
        """写入原始流，并把进度行同步到界面日志。

        进行中的帧就地刷新同一行；进度条换行结束时把该行定格，
        并写入文件日志。有无控制台都走这条路径。
        """
        if self._orig is not None:
            try:
                self._orig.write(s)
            except Exception:
                pass
        text = _ANSI_RE.sub('', s)
        body = text.strip('\r\n')
        if body and body != self._last:
            self._last = body
            self._live = True
            _publish_tqdm_progress(body, done=False)
        elif body:
            self._live = True
        if text.endswith('\n'):
            self._finish()

    def _finish(self) -> None:
        """进度条换行结束：定格当前行并写入文件。"""
        if not self._live or not self._last:
            return
        _publish_tqdm_progress(self._last, done=True)
        self._live = False

    def flush(self) -> None:
        """透传 flush。"""
        if self._orig is None:
            return
        try:
            self._orig.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        """无控制台或原始流不可用时视为非终端。"""
        if self._orig is None:
            return False
        try:
            return bool(self._orig.isatty())
        except Exception:
            return False

    def __getattr__(self, name: str):
        """其他属性委托给原始流。"""
        return getattr(self._orig, name)


def _publish_tqdm_progress(clean: str, *, done: bool) -> None:
    """把 tqdm 进度送进界面日志。

    ``done=False`` 时界面就地刷新当前进度行；``done=True`` 时定格该行，
    并写入文件。文件不记录中间帧，避免训练日志被进度刷屏。

    Args:
        clean: 已去掉 ANSI 和控制符的进度文本。
        done: 进度条是否已经换行结束。
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    level = "PROGRESS_DONE" if done else "PROGRESS"
    signal_log_handler.log_emitted.emit(level, clean, ts, False)
    if not done or _file_handler is None:
        return
    record = logging.LogRecord(
        "openly.share", logging.INFO, "", 0, clean, (), None,
    )
    _file_handler.handle(record)


def enable_tqdm_capture() -> None:
    """启用 tqdm 进度条日志捕获。

    Monkey-patch ``TQDM.__init__``，将 ``_TQDMLogStream`` 注入为
    tqdm 的输出流（原 ``sys.stdout``）。进度行在界面日志中就地刷新，
    有无控制台都一样；结束时的那一行再写入文件。

    幂等调用。训练或验证结束后应调用 ``disable_tqdm_capture()`` 恢复。
    """
    global _tqdm_patched, _tqdm_orig_init

    if _tqdm_patched:
        return

    from ultralytics.utils.tqdm import TQDM

    _tqdm_orig_init = TQDM.__init__

    def _patched_init(
        self,
        iterable=None,
        desc=None,
        total=None,
        leave=True,
        file=None,
        mininterval=0.1,
        disable=None,
        unit="it",
        unit_scale=True,
        unit_divisor=1000,
        bar_format=None,
        initial=0,
        **kwargs,
    ) -> None:
        if file is None:
            import sys
            file = _TQDMLogStream(sys.stdout)
        _tqdm_orig_init(
            self, iterable, desc, total, leave, file,
            mininterval, disable, unit, unit_scale, unit_divisor,
            bar_format, initial, **kwargs,
        )

    TQDM.__init__ = _patched_init
    _tqdm_patched = True


def disable_tqdm_capture() -> None:
    """恢复 tqdm 原始行为，停止进度条日志捕获。

    幂等调用。
    """
    global _tqdm_patched, _tqdm_orig_init

    if not _tqdm_patched:
        return

    from ultralytics.utils.tqdm import TQDM

    TQDM.__init__ = _tqdm_orig_init
    _tqdm_orig_init = None
    _tqdm_patched = False


# ═══════════════════════════════════════════════════════
# ERROR 及以上级别自动弹窗
# ═══════════════════════════════════════════════════════

_error_popup_enabled = False


def enable_error_popups() -> None:
    """启用 ERROR 及以上级别的自动弹窗提示。

    监听 ``signal_log_handler.log_emitted``，对 ERROR 和 CRITICAL
    级别的日志自动弹窗。弹窗样式跟级别走：INFO 为提示，WARNING 为警告，
    ERROR / CRITICAL 为错误。

    ``show_popups`` 参数可覆盖默认行为：

    - ``LOGGER.info("msg", show_popups=True)`` → 强制弹出提示（不限级别）
    - ``LOGGER.error("msg", show_popups=False)`` → 禁止弹窗（仅记录日志）
    - ``LOGGER.error("msg")`` → 默认行为：ERROR/CRITICAL 弹窗

    应在 QApplication 创建后调用（如 ``OpenLYApplication.initialize()`` 中）。
    相同消息 3 秒内不重复弹窗，防止日志刷屏导致弹窗风暴。
    """
    global _error_popup_enabled

    if _error_popup_enabled:
        return
    _error_popup_enabled = True

    _last: dict[str, float] = {}  # message → last_popup_time

    def _on_log(level: str, message: str, _timestamp: str, show_popups: bool | None) -> None:
        # show_popups 显式控制：
        #   True  → 强制弹窗（不限级别）
        #   False → 禁止弹窗
        #   None  → 默认规则：仅 ERROR / CRITICAL 弹窗
        if show_popups is False:
            return
        if show_popups is None and level not in ("ERROR", "CRITICAL"):
            return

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
        from PySide6.QtCore import QCoreApplication
        from openly.ui.framework.dialogs import MessageDialog
        from PySide6.QtWidgets import QApplication

        parent = QApplication.activeWindow()
        if level == "CRITICAL":
            MessageDialog.critical(parent, QCoreApplication.translate("Dialog", "严重错误"), message)
        elif level == "ERROR":
            MessageDialog.critical(parent, QCoreApplication.translate("Dialog", "错误"), message)
        elif level == "WARNING":
            MessageDialog.warning(parent, QCoreApplication.translate("Dialog", "警告"), message)
        else:
            MessageDialog.information(parent, QCoreApplication.translate("Dialog", "提示"), message)

    signal_log_handler.log_emitted.connect(_on_log)
