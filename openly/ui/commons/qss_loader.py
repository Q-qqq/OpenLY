"""QSS 样式表加载模块。"""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtWidgets import QApplication

_URL_RE = re.compile(r"""url\(\s*['\"]?([^)'\"]+)['\"]?\s*\)""")


def _resolve_qss_urls(qss: str, style_dir: Path) -> str:
    """把相对 ``url()`` 改成绝对路径。

    ``setStyleSheet`` 按进程工作目录解析相对路径，与样式表文件位置无关。

    Args:
        qss: 样式表原文。
        style_dir: 样式表所在目录。

    Returns:
        替换后的样式表。
    """

    def repl(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        if raw.startswith((":", "http:", "https:")) or Path(raw).is_absolute():
            return match.group(0)
        resolved = (style_dir / raw).resolve().as_posix()
        return f'url("{resolved}")'

    return _URL_RE.sub(repl, qss)


def load_qss_style_sheet(
    app: QApplication,
    style_name: str,
    app_root: str | Path,
) -> None:
    """加载 QSS 样式表并应用到应用程序。

    Args:
        app: QApplication 实例。
        style_name: 样式名称（如 "technology"、"cute"）。
        app_root: 应用根目录路径。
    """
    style_path = Path(app_root) / "resources" / "styles" / f"{style_name}.qss"
    with open(style_path, encoding="utf-8") as f:
        qss = f.read()
    app.setStyleSheet(_resolve_qss_urls(qss, style_path.parent))
