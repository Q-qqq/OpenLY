"""数据集格式导出器基类。"""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class BaseDatasetExporter(ABC):
    """外部数据集格式导出器抽象基类。"""

    format_id: str = ""
    supported_tasks: frozenset[str] = frozenset()

    def __init__(self, project_task: str) -> None:
        """初始化导出器。

        Args:
            project_task: 当前项目任务类型。
        """
        self.project_task = project_task
        self._out_dir: Path | None = None
        self._class_names: list[str] = []
        self._written_paths: list[str] = []

    def check_task_compatible(self) -> None:
        """校验当前项目任务是否与本导出器兼容。

        Raises:
            ValueError: 任务不兼容时。
        """
        if self.supported_tasks and self.project_task not in self.supported_tasks:
            allowed = "、".join(sorted(self.supported_tasks))
            raise ValueError(
                f"格式 {self.format_id} 不适用于当前任务「{self.project_task}」，"
                f"仅支持：{allowed}"
            )

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        """创建输出目录并记录种类列表。

        Args:
            out_dir: 导出根目录。
            class_names: 项目种类名称列表。
        """
        self.check_task_compatible()
        self._out_dir = Path(out_dir).resolve()
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._class_names = list(class_names)
        self._written_paths = []

    @property
    def written_paths(self) -> list[str]:
        """本次导出已写入的文件路径（供取消回滚）。"""
        return list(self._written_paths)

    def _track(self, path: str | Path) -> Path:
        """记录已写出路径。"""
        p = Path(path)
        self._written_paths.append(str(p))
        return p

    @staticmethod
    def copy_image(src: str | Path, dst: str | Path) -> Path:
        """复制图像到目标路径（自动创建父目录）。"""
        dst_p = Path(dst)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst_p))
        return dst_p

    @abstractmethod
    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        """写出单张图像及其标注。

        Args:
            info: 图像元数据。
            src_image: 源图像绝对路径。
            instances: 真实标签（建议已设置 ori_shape / class_names）。
        """
        ...

    def finalize(self) -> None:
        """写出汇总文件（yaml / 合并 JSON 等）。默认无操作。"""
        return
