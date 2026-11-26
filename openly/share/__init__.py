"""OpenLY 共享数据与工具模块。

包含数据模型、枚举、文件 I/O 及日志记录器等跨模块共享的基础设施。

``import openly.share`` 时自动配置 FileHandler + SignalLogHandler，
日志按日期写入 ``ROOT/logs/app_YYYY-MM-DD.log`` 并通过
``signal_log_handler.log_emitted`` 信号桥接到 UI。
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

# 项目根目录（share/__init__.py → share/ → openly/ → OpenLY-pro/）
ROOT = Path(__file__).resolve().parents[2]

# ── 版本号（唯一手改点：openly/share/version.py）────────
from openly.share.version import __version__ as __version__  # noqa: E402

# ── 支持的图像格式 ──────────────────────────────────────
IMG_FORMATS = frozenset({
    "avif", "bmp", "dng", "heic", "heif",
    "jp2", "jpeg", "jpg", "mpo", "png",
    "tif", "tiff", "webp",
})

# ── 日志模块（从 logging_ 子模块导入并重导出）────────
from openly.share.logging_ import (  # noqa: E402  — 必须在 ROOT 定义后导入
    enable_error_popups,
    LOGGER,
    LYLogger,
    setup_logging,
    SignalLogHandler,
    signal_log_handler,
)
from openly.share.ops.dataset import (  # noqa: E402
    NUM_THREADS,
    check_class_names,
    check_cls_dataset,
    check_det_dataset,
)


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
