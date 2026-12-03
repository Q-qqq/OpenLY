"""YOLOE 视觉示例选择 —— 列出数据集图像和真实标注。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QAbstractListModel,
    QCoreApplication,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
)

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.Pathes import PATHES
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Box, Bboxes
from openly.share.datamodel.LYSegment import Segment, Segments
from openly.share.file_io import read_json, read_yaml, write_json
from openly.share.ops.labels import img2label_paths, read_label_file
from openly.modules.training.models.yolo.mixins.predict_io import collect_dataset_images


@dataclass
class SavedPrompt:
    """一条已保存的视觉示例。``paths`` 为数据集中的绝对路径。"""

    name: str
    paths: list[str]


@dataclass
class PromptImage:
    """一张可选的视觉示例。"""

    path: str
    split: str
    instances: AnnotationInstances
    width: int = 0
    height: int = 0

    @property
    def filename(self) -> str:
        """文件名。"""
        return Path(self.path).name

    @property
    def has_boxes(self) -> bool:
        """是否至少有一个可用于示例的框。"""
        boxes = self.instances.bboxes
        return boxes is not None and len(boxes) > 0


class YoloePromptListModel(QAbstractListModel):
    """示例图像列表。``UserRole`` 返回 ``PromptImage``。"""

    def __init__(self, images: list[PromptImage], parent=None) -> None:
        super().__init__(parent)
        self._images = images

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: N802
        """行数。"""
        if parent.isValid():
            return 0
        return len(self._images)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        """按角色返回文件名或 ``PromptImage``。"""
        if not index.isValid() or not (0 <= index.row() < len(self._images)):
            return None
        item = self._images[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return item.filename
        if role == Qt.ItemDataRole.UserRole:
            return item
        return None

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        """没有标注的图像只显示，不能选中。"""
        if not index.isValid() or not (0 <= index.row() < len(self._images)):
            return Qt.ItemFlag.NoItemFlags
        item = self._images[index.row()]
        flags = Qt.ItemFlag.ItemIsEnabled
        if item.has_boxes:
            flags |= Qt.ItemFlag.ItemIsSelectable
        return flags


class YoloePromptViewModel(Observable):
    """扫描训练集和验证集，读真实标签供选图对话框使用。"""

    def __init__(self, task: str, parent=None) -> None:
        """加载当前数据集的图像和标注。

        Args:
            task: 任务类型。``segment`` / ``yoloe`` 时按多边形解析，其余按检测框解析。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._task = task
        self.class_names: list[str] = []
        self.images: list[PromptImage] = []
        self._prompts: list[SavedPrompt] = []
        self._active = ""
        self._last_paths: list[str] = []
        self._mode = "text"
        self._known: dict[str, str] = {}
        self._load()
        self._load_prompts()

    @property
    def prompts(self) -> list[SavedPrompt]:
        """已保存的提示，顺序与文件一致。"""
        return list(self._prompts)

    @property
    def active_name(self) -> str:
        """上次确定时正在使用的提示名。没有已命名提示时为空。"""
        return self._active

    @property
    def mode(self) -> str:
        """示例方式：``text`` 或 ``visual``。"""
        return self._mode

    def set_mode(self, mode: str) -> None:
        """设置示例方式（不立即写盘，确定时一并保存）。

        Args:
            mode: ``text`` 或 ``visual``。
        """
        self._mode = "visual" if str(mode or "").strip().lower() == "visual" else "text"

    def initial_paths(self) -> list[str]:
        """打开对话框时应勾选的图像。优先用上次的提示，否则用上次的勾选。"""
        if self._active:
            for prompt in self._prompts:
                if prompt.name == self._active:
                    return list(prompt.paths)
        return list(self._last_paths)

    def paths_of(self, name: str) -> list[str]:
        """某条提示里的图像路径。不存在时返回空列表。"""
        for prompt in self._prompts:
            if prompt.name == name:
                return list(prompt.paths)
        return []

    def create_prompt(self, name: str, paths: list[str]) -> str:
        """用当前勾选新建一条提示并立即写盘。

        Args:
            name: 提示名称。
            paths: 当前勾选的图像绝对路径。

        Returns:
            失败原因。成功返回空字符串。
        """
        title = name.strip()
        if not title:
            return QCoreApplication.translate("YoloePrompt", "请输入提示名称")
        if any(prompt.name == title for prompt in self._prompts):
            return QCoreApplication.translate("YoloePrompt", "已有同名提示")
        cleaned = self._known_paths(paths)
        if not cleaned:
            return QCoreApplication.translate("YoloePrompt", "请至少选择一张带标注的图像")
        previous_active = self._active
        previous_last = list(self._last_paths)
        self._prompts.append(SavedPrompt(name=title, paths=cleaned))
        self._active = title
        self._last_paths = list(cleaned)
        if not self._save():
            self._prompts.pop()
            self._active = previous_active
            self._last_paths = previous_last
            return QCoreApplication.translate("YoloePrompt", "保存提示失败")
        LOGGER.info(f"新建视觉示例提示 name={title} count={len(cleaned)}")
        return ""

    def delete_prompt(self, name: str) -> str:
        """删除一条提示并立即写盘。

        Args:
            name: 提示名称。

        Returns:
            失败原因。成功返回空字符串。
        """
        if not name:
            return QCoreApplication.translate("YoloePrompt", "请先选择要删除的提示")
        kept = [prompt for prompt in self._prompts if prompt.name != name]
        if len(kept) == len(self._prompts):
            return QCoreApplication.translate("YoloePrompt", "提示不存在")
        previous = self._prompts
        previous_active = self._active
        self._prompts = kept
        if self._active == name:
            self._active = ""
        if not self._save():
            self._prompts = previous
            self._active = previous_active
            return QCoreApplication.translate("YoloePrompt", "保存提示失败")
        LOGGER.info(f"删除视觉示例提示 name={name}")
        return ""

    def commit_selection(self, name: str, paths: list[str], mode: str = "text") -> str:
        """把当前勾选与示例方式写回，并记为下次打开时的选择。

        Args:
            name: 正在编辑的提示名。为空则只更新上次勾选。
            paths: 当前勾选的图像绝对路径。``text`` 模式允许为空。
            mode: ``text`` 或 ``visual``。

        Returns:
            失败原因。成功返回空字符串。
        """
        previous_last = list(self._last_paths)
        previous_active = self._active
        previous_mode = self._mode
        previous_paths = {
            prompt.name: list(prompt.paths) for prompt in self._prompts
        }
        self.set_mode(mode)
        cleaned = self._known_paths(paths)
        if self._mode == "visual" and not cleaned:
            return QCoreApplication.translate("YoloePrompt", "请至少选择一张带标注的图像")
        if cleaned:
            self._last_paths = cleaned
            self._active = ""
            for prompt in self._prompts:
                if prompt.name == name:
                    prompt.paths = cleaned
                    self._active = name
                    break
        if not self._save():
            self._last_paths = previous_last
            self._active = previous_active
            self._mode = previous_mode
            for prompt in self._prompts:
                prompt.paths = previous_paths.get(prompt.name, prompt.paths)
            return QCoreApplication.translate("YoloePrompt", "保存提示失败")
        LOGGER.info(
            f"YOLOE 示例已记住 mode={self._mode} active={self._active or '-'} "
            f"count={len(cleaned)}"
        )
        return ""

    @property
    def annotated_count(self) -> int:
        """带标注的图像数量。"""
        return sum(1 for image in self.images if image.has_boxes)

    def _load(self) -> None:
        """读取类别名和 train/val 图像。失败时列表为空。"""
        try:
            self.class_names = _class_names()
            images: list[PromptImage] = []
            for path, split in collect_dataset_images(["train", "val"]):
                instances = _read_instances(path, self._task, self.class_names)
                images.append(PromptImage(path=path, split=split, instances=instances))
            self.images = images
            LOGGER.info(
                f"YOLOE 示例图像已列出 count={len(images)} annotated={self.annotated_count}"
            )
        except Exception:
            LOGGER.exception("加载 YOLOE 示例图像失败")
            self.images = []
        self._known = {}
        for image in self.images:
            self._known[_path_key(image.path)] = image.path

    def _load_prompts(self) -> None:
        """读取提示库。缺失的图像跳过，文件不存在则保持空库。"""
        path = PATHES.get_yoloe_prompts_path()
        try:
            data = read_json(path)
        except Exception:
            LOGGER.exception(f"读取视觉示例提示失败 path={path}")
            return
        prompts: list[SavedPrompt] = []
        skipped = 0
        for item in data.get("prompts", []) or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "") or "").strip()
            if not name or any(prompt.name == name for prompt in prompts):
                continue
            kept, missing = self._resolve_saved(item.get("paths", []))
            skipped += missing
            prompts.append(SavedPrompt(name=name, paths=kept))
        last, missing = self._resolve_saved(data.get("last_paths", []))
        skipped += missing
        active = str(data.get("active", "") or "")
        if not any(prompt.name == active for prompt in prompts):
            active = ""
        mode = str(data.get("mode", "text") or "text").strip().lower()
        if mode not in ("text", "visual"):
            mode = "text"
        self._prompts = prompts
        self._last_paths = last
        self._active = active
        self._mode = mode
        if skipped:
            LOGGER.warning(f"视觉示例中的图像已不在数据集，已跳过 count={skipped} path={path}")

    def _resolve_saved(self, raw_paths: object) -> tuple[list[str], int]:
        """把存盘路径还原成当前数据集里的绝对路径。"""
        if not isinstance(raw_paths, list):
            return [], 0
        kept: list[str] = []
        seen: set[str] = set()
        missing = 0
        root = PATHES.project_dir
        for raw in raw_paths:
            text = str(raw or "").strip()
            if not text:
                continue
            candidate = Path(text)
            if not candidate.is_absolute():
                candidate = root / candidate
            known = self._known.get(_path_key(candidate))
            if known is None:
                missing += 1
                continue
            if known in seen:
                continue
            seen.add(known)
            kept.append(known)
        return kept, missing

    def _known_paths(self, paths: list[str]) -> list[str]:
        """只保留当前数据集里有标注的图像，并按列表顺序去重。"""
        annotated = {image.path for image in self.images if image.has_boxes}
        kept: list[str] = []
        seen: set[str] = set()
        for path in paths:
            known = self._known.get(_path_key(path))
            if known is None or known not in annotated or known in seen:
                continue
            seen.add(known)
            kept.append(known)
        return kept

    def _save(self) -> bool:
        """按与加载相同的结构写回提示库。"""
        path = PATHES.get_yoloe_prompts_path()
        data = {
            "active": self._active,
            "mode": self._mode,
            "last_paths": [_relative_path(item) for item in self._last_paths],
            "prompts": [
                {"name": prompt.name, "paths": [_relative_path(item) for item in prompt.paths]}
                for prompt in self._prompts
            ],
        }
        try:
            write_json(path, data)
        except Exception:
            LOGGER.exception(f"保存视觉示例提示失败 path={path}")
            return False
        return True


def _path_key(path: str | Path) -> str:
    """用解析后的绝对路径比较同一张图。解析失败时退回原字符串。"""
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _relative_path(path: str) -> str:
    """尽量存成相对项目根目录的路径。"""
    root = PATHES.project_dir
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return str(Path(path))


def _class_names() -> list[str]:
    """从数据集 yaml 读取类别名，dict 按类别 id 排序。"""
    path = PATHES.get_dataset_yaml_path()
    if not path.exists():
        LOGGER.warning(f"数据集 yaml 不存在 path={path}，类别名为空")
        return []
    data = read_yaml(path) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        def _key(item: object) -> int:
            try:
                return int(item)
            except (TypeError, ValueError):
                return 0
        return [str(names[key]) for key in sorted(names, key=_key)]
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return []


def _read_instances(path: str, task: str, class_names: list[str]) -> AnnotationInstances:
    """读取一张图的真实 YOLO 标签。"""
    label_file = img2label_paths([path])[0]
    rows = read_label_file(label_file)
    if not rows:
        return AnnotationInstances(normalized=True, im_file=path, class_names=list(class_names))
    if task in ("segment", "yoloe"):
        return _segment_instances(path, rows, class_names)
    return _detect_instances(path, rows, class_names)


def _detect_instances(
    path: str,
    rows: list[np.ndarray],
    class_names: list[str],
) -> AnnotationInstances:
    """检测标签：``cls cx cy w h``。长行按多边形外接框处理。"""
    boxes: list[Box] = []
    for row in rows:
        parsed = _row_box(row)
        if parsed is None:
            continue
        cls_id, x1, y1, x2, y2 = parsed
        boxes.append(Box(x1, y1, x2, y2, cls=cls_id))
    return AnnotationInstances(
        bboxes=Bboxes(boxes) if boxes else None,
        normalized=True,
        im_file=path,
        class_names=list(class_names),
    )


def _segment_instances(
    path: str,
    rows: list[np.ndarray],
    class_names: list[str],
) -> AnnotationInstances:
    """分割标签：``cls x1 y1 x2 y2 ...``，同时保留外接框。"""
    boxes: list[Box] = []
    segments: list[Segment] = []
    for row in rows:
        if len(row) < 5:
            continue
        cls_id = int(row[0])
        coords = row[1:]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        if len(coords) < 4:
            continue
        if len(coords) == 4:
            cx, cy, bw, bh = coords
            boxes.append(Box(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, cls=cls_id))
            continue
        points = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        boxes.append(Box(float(x1), float(y1), float(x2), float(y2), cls=cls_id))
        segments.append(Segment(points, cls=cls_id))
    return AnnotationInstances(
        bboxes=Bboxes(boxes) if boxes else None,
        segments=Segments(segments) if segments else None,
        normalized=True,
        im_file=path,
        class_names=list(class_names),
    )


def _row_box(row: np.ndarray) -> tuple[int, float, float, float, float] | None:
    """一行标签转归一化 xyxy。无法识别时返回 None。"""
    if len(row) < 5:
        return None
    cls_id = int(row[0])
    coords = row[1:]
    if len(coords) == 4:
        cx, cy, bw, bh = (float(v) for v in coords)
        return cls_id, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    if len(coords) >= 6 and len(coords) % 2 == 0:
        points = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        return cls_id, float(x1), float(y1), float(x2), float(y2)
    return None
