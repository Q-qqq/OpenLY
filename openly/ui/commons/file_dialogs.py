"""文件对话框工具模块。

提供 Qt 文件/文件夹选择器的便捷封装，自动记住上次路径。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QWidget

from openly.core.settings import AppSettings


def get_existing_directory(
    app_settings: AppSettings,
    parent: QWidget | None = None,
    caption: str = "",
    directory: str = "",
) -> str:
    """打开文件夹选择对话框并记住路径。

    Args:
        app_settings: 应用设置（用于读写 default_dir）。
        parent: 父窗口。
        caption: 对话框标题。
        directory: 初始打开路径（为空则使用上次路径）。

    Returns:
        选中的文件夹路径（空字符串表示取消）。
    """
    if not directory:
        directory = app_settings.default_dir
    result = QFileDialog.getExistingDirectory(parent, caption, directory)
    if result:
        app_settings.default_dir = result
    return result


def get_open_file_name(
    app_settings: AppSettings,
    parent: QWidget | None = None,
    caption: str = "",
    directory: str = "",
    file_filter: str = "",
) -> tuple[str, str]:
    """打开单个文件选择对话框并记住路径。

    Args:
        app_settings: 应用设置（用于读写 default_file）。
        parent: 父窗口。
        caption: 对话框标题。
        directory: 初始打开路径（为空则使用上次路径）。
        file_filter: 文件类型过滤器，例如 ``"Images (*.jpg *.png)"``。

    Returns:
        ``(文件路径, 文件类型)`` 元组。
    """
    if not directory:
        directory = app_settings.default_file
    file_path, file_type = QFileDialog.getOpenFileName(
        parent, caption, directory, file_filter
    )
    if file_path:
        app_settings.default_file = str(Path(file_path).parent)
    return file_path, file_type


def get_open_file_names(
    app_settings: AppSettings,
    parent: QWidget | None = None,
    caption: str = "",
    directory: str = "",
    file_filter: str = "",
) -> tuple[list[str], str]:
    """打开多文件选择对话框并记住路径。

    Args:
        app_settings: 应用设置（用于读写 default_file）。
        parent: 父窗口。
        caption: 对话框标题。
        directory: 初始打开路径（为空则使用上次路径）。
        file_filter: 文件类型过滤器。

    Returns:
        ``(文件路径列表, 文件类型)`` 元组。
    """
    if not directory:
        directory = app_settings.default_file
    files, file_type = QFileDialog.getOpenFileNames(
        parent, caption, directory, file_filter
    )
    if files:
        app_settings.default_file = str(Path(files[0]).parent)
    return files, file_type
