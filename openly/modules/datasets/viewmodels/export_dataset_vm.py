"""导出数据集弹窗 ViewModel。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject

from openly.core.observable import Observable
from openly.modules.datasets.models.exporters import FORMAT_LABELS, formats_for_task
from openly.modules.datasets.models.importers.types import DatasetFormat


class ExportDatasetViewModel(Observable):
    """导出数据集弹窗的 ViewModel。"""

    def __init__(
        self,
        project_task: str,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._project_task = project_task
        self._export_path: str = ""
        available = formats_for_task(project_task)
        default_fmt = DatasetFormat.YOLO.value
        if available:
            default_fmt = FORMAT_LABELS.get(available[0], default_fmt)
        self._format: str = default_fmt

    @property
    def project_task(self) -> str:
        return self._project_task

    @property
    def export_path(self) -> str:
        return self._export_path

    @export_path.setter
    def export_path(self, value: str) -> None:
        self._export_path = value.strip()

    @property
    def format(self) -> str:
        return self._format

    @format.setter
    def format(self, value: str) -> None:
        self._format = value

    @staticmethod
    def format_from_label(label: str) -> str:
        """界面格式名 → 格式 id。"""
        return FORMAT_LABELS.get(label, label.lower())

    def available_format_labels(self) -> list[str]:
        """当前任务可用的格式标签。"""
        return formats_for_task(self._project_task)

    def validate_for_export(self) -> str | None:
        """校验导出参数。

        Returns:
            错误消息；通过时返回 None。
        """
        if not self._export_path:
            return "请选择导出路径"
        path = Path(self._export_path)
        if not path.exists() or not path.is_dir():
            return f"导出路径不存在或不是目录：{self._export_path}"
        if not self._format:
            return "请选择导出格式"
        labels = self.available_format_labels()
        label_to_fmt = {lbl: FORMAT_LABELS[lbl] for lbl in labels}
        if self._format not in label_to_fmt.values():
            return f"当前任务「{self._project_task}」不支持格式 {self._format}"
        return None
