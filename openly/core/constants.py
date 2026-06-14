"""OpenLY 核心常量模块。

提供应用级别的常量定义，零外部依赖（不依赖 Qt、ultralytics 等）。
"""

from pathlib import Path

__version__ = "洛业LY:2.2.3"

# 项目根目录（openly/ 的父级，即 OpenLY-pro）
FILE = Path(__file__).resolve()
ROOT = FILE.parents[2]  # openly/core/constants.py → openly/ → OpenLY-pro/


def get_app_root() -> Path:
    """返回应用根目录（兼容旧 APP_ROOT）。"""
    return ROOT
