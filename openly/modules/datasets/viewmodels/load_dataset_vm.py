"""加载数据集弹窗 ViewModel。

负责解析外部数据集、维护种类映射默认值，并向 DatasetViewModel 交付导入参数。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.modules.datasets.models.importers import parse_dataset
from openly.modules.datasets.models.importers.task_compat import (
    DatasetTaskMismatchError,
    task_display_name,
)
from openly.modules.datasets.models.importers.types import (
    ClassAction,
    ClassMapping,
    ClassMappingEntry,
    DatasetFormat,
    ParsedDataset,
    SplitMode,
)
from openly.share import LOGGER


# 界面显示名 → 格式 id
_FORMAT_LABELS: dict[str, str] = {
    "YOLO": DatasetFormat.YOLO.value,
    "COCO": DatasetFormat.COCO.value,
    "VOC": DatasetFormat.VOC.value,
    "PNG": DatasetFormat.PNG.value,
    "HK": DatasetFormat.HK.value,
}

_SPLIT_LABELS: dict[str, str] = {
    "保持源划分": SplitMode.KEEP.value,
    "训练集": SplitMode.TRAIN.value,
    "验证集": SplitMode.VAL.value,
    "非训练集": SplitMode.NOT_TRAIN.value,
}


class LoadDatasetViewModel(Observable):
    """加载数据集弹窗的 ViewModel。"""

    parse_finished = Signal(object)  # ParsedDataset
    error_occurred = Signal(str)     # 解析失败提示
    task_mismatch = Signal(str)      # 数据集任务与项目任务不一致提示

    def __init__(
        self,
        project_task: str,
        current_classes: list[str],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._project_task = project_task
        self._current_classes = list(current_classes)
        self._dataset_path: str = ""
        self._format: str = DatasetFormat.YOLO.value
        self._split_mode: str = SplitMode.KEEP.value
        self._parsed: ParsedDataset | None = None
        self._mappings: ClassMapping = {}

    # ── 属性 ──────────────────────────────────────────────

    @property
    def dataset_path(self) -> str:
        return self._dataset_path

    @dataset_path.setter
    def dataset_path(self, value: str) -> None:
        self._dataset_path = value.strip()
        self._parsed = None
        self._mappings = {}

    @property
    def format(self) -> str:
        return self._format

    @format.setter
    def format(self, value: str) -> None:
        self._format = value
        self._parsed = None
        self._mappings = {}

    @property
    def split_mode(self) -> str:
        return self._split_mode

    @split_mode.setter
    def split_mode(self, value: str) -> None:
        self._split_mode = value

    @property
    def current_classes(self) -> list[str]:
        return list(self._current_classes)

    @property
    def project_task(self) -> str:
        return self._project_task

    @property
    def project_task_name(self) -> str:
        """当前项目任务的中文显示名。"""
        return task_display_name(self._project_task)

    @property
    def parsed_task_name(self) -> str:
        """已解析数据集的任务中文显示名（未解析或无法判断时为空串）。"""
        if self._parsed is None or not self._parsed.task:
            return ""
        return task_display_name(self._parsed.task)

    @property
    def parsed(self) -> ParsedDataset | None:
        return self._parsed

    @property
    def mappings(self) -> ClassMapping:
        return dict(self._mappings)

    # ── 界面辅助 ──────────────────────────────────────────

    @staticmethod
    def format_from_label(label: str) -> str:
        """界面格式名 → 格式 id。"""
        return _FORMAT_LABELS.get(label, label.lower())

    @staticmethod
    def split_from_label(label: str) -> str:
        """界面划分名 → SplitMode 值。"""
        return _SPLIT_LABELS.get(label, SplitMode.KEEP.value)

    @staticmethod
    def action_labels() -> list[str]:
        """操作列下拉选项。"""
        return ["合并到现有", "新增种类", "不导入"]

    def available_action_labels(self, src_name: str) -> list[str]:
        """返回某个源种类可用的操作。

        当前数据集已存在同名种类时，不允许「新增种类」。
        """
        labels = self.action_labels()
        if self._name_exists(src_name):
            return [label for label in labels if label != "新增种类"]
        return labels

    def can_add_class(self, name: str) -> bool:
        """名称尚未出现在当前数据集时才允许新增。"""
        return not self._name_exists(name)

    def _name_exists(self, name: str) -> bool:
        return name in self._current_classes

    @staticmethod
    def action_from_label(label: str) -> ClassAction:
        """操作显示名 → ClassAction。"""
        return {
            "合并到现有": ClassAction.MERGE,
            "新增种类": ClassAction.ADD,
            "不导入": ClassAction.SKIP,
        }.get(label, ClassAction.ADD)

    @staticmethod
    def label_from_action(action: ClassAction) -> str:
        """ClassAction → 操作显示名。"""
        return {
            ClassAction.MERGE: "合并到现有",
            ClassAction.ADD: "新增种类",
            ClassAction.SKIP: "不导入",
        }.get(action, "新增种类")

    # ── 操作 ──────────────────────────────────────────────

    def parse(self) -> ParsedDataset | None:
        """按当前路径与格式解析数据集。

        Returns:
            解析结果；失败时返回 None 并发射 ``error_occurred``。
        """
        if not self._dataset_path:
            self.error_occurred.emit("请先选择数据集路径。")
            return None
        if not Path(self._dataset_path).is_dir():
            self.error_occurred.emit(f"路径不存在或不是目录：{self._dataset_path}")
            return None
        try:
            parsed = parse_dataset(
                self._dataset_path, self._format, self._project_task,
            )
        except DatasetTaskMismatchError as e:
            # 数据集任务与项目任务不一致属于业务校验失败，非解析异常
            LOGGER.warning(
                f"数据集任务与项目任务不一致 path={self._dataset_path} "
                f"format={self._format} project_task={self._project_task}"
            )
            self.task_mismatch.emit(str(e))
            return None
        except ValueError as e:
            LOGGER.warning(f"解析外部数据集失败 path={self._dataset_path} format={self._format}: {e}")
            self.error_occurred.emit(str(e))
            return None
        except Exception:
            LOGGER.exception(
                f"解析外部数据集异常 path={self._dataset_path} format={self._format}"
            )
            self.error_occurred.emit(f"解析失败，请检查数据集结构（格式={self._format}）。")
            return None

        self._parsed = parsed
        self._mappings = self._build_default_mappings(parsed.classes)
        self.parse_finished.emit(parsed)
        LOGGER.info(
            f"解析外部数据集完成 path={self._dataset_path} format={self._format} "
            f"classes={len(parsed.classes)} items={len(parsed.items)}"
        )
        return parsed

    def _build_default_mappings(self, src_classes: list[str]) -> ClassMapping:
        """同名 → 合并；否则 → 新增。"""
        current_set = set(self._current_classes)
        mappings: ClassMapping = {}
        for name in src_classes:
            if name in current_set:
                mappings[name] = ClassMappingEntry(
                    src_name=name,
                    action=ClassAction.MERGE,
                    target_name=name,
                )
            else:
                mappings[name] = ClassMappingEntry(
                    src_name=name,
                    action=ClassAction.ADD,
                    target_name=name,
                )
        return mappings

    def set_mapping(
        self,
        src_name: str,
        action: ClassAction,
        target_name: str | None = None,
    ) -> None:
        """更新单个源种类的映射。"""
        if action == ClassAction.MERGE:
            tgt = target_name or (
                src_name if src_name in self._current_classes
                else (self._current_classes[0] if self._current_classes else None)
            )
            self._mappings[src_name] = ClassMappingEntry(
                src_name=src_name, action=action, target_name=tgt,
            )
        elif action == ClassAction.ADD:
            name = target_name or src_name
            if not self.can_add_class(name):
                # 同名已存在则不允许新增，回退为合并到该种类
                self._mappings[src_name] = ClassMappingEntry(
                    src_name=src_name, action=ClassAction.MERGE, target_name=name,
                )
                return
            self._mappings[src_name] = ClassMappingEntry(
                src_name=src_name, action=action, target_name=name,
            )
        else:
            self._mappings[src_name] = ClassMappingEntry(
                src_name=src_name, action=ClassAction.SKIP, target_name=None,
            )

    def validate_for_import(self) -> str | None:
        """导入前校验。

        Returns:
            错误信息；通过时返回 None。
        """
        if self._parsed is None:
            return "请先解析数据集。"
        if not self._mappings:
            return "种类映射为空。"
        active = [
            m for m in self._mappings.values()
            if m.action != ClassAction.SKIP
        ]
        if not active:
            return "至少需要导入一个种类（不能全部「不导入」）。"
        for m in active:
            if m.action == ClassAction.MERGE:
                if not m.target_name:
                    return f"种类「{m.src_name}」选择合并时必须指定目标种类。"
                if m.target_name not in self._current_classes:
                    return f"目标种类「{m.target_name}」不在当前数据集中。"
            elif m.action == ClassAction.ADD:
                new_name = m.target_name or m.src_name
                if not self.can_add_class(new_name):
                    return (
                        f"种类「{new_name}」已存在于当前数据集，"
                        f"不能使用「新增种类」，请改为「合并到现有」或「不导入」。"
                    )
        return None
