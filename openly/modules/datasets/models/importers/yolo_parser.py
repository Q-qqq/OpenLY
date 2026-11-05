"""YOLO 格式外部数据集解析器。"""

from __future__ import annotations

from pathlib import Path

from openly.data.formats.labels import get_im_files
from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.types import (
    ParsedDataset,
    ParsedItem,
    ParsedLabel,
)
from openly.share import IMG_FORMATS, LOGGER
from openly.share.file_io import read_yaml
from openly.share.ops.labels import img2label_paths, read_label_file


class YoloParser(BaseDatasetParser):
    """解析 YOLO 标准目录（含 data.yaml）或分类 ImageFolder 结构。"""

    format_id = "yolo"
    supported_tasks = frozenset({
        "detect", "segment", "yoloe", "obb", "pose", "keypoints", "classify", "semantic",
    })

    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析 YOLO 数据集。

        Args:
            dataset_path: 数据集根路径。

        Returns:
            ``ParsedDataset``。

        Raises:
            ValueError: 结构无效或数据集任务与项目任务不一致。
        """
        self.check_task_compatible()
        root = Path(dataset_path).resolve()
        if not root.is_dir():
            raise ValueError(f"路径不存在或不是目录：{root}")

        yaml_hit = self._find_names_yaml(root)
        if yaml_hit is not None:
            if self.project_task == "classify":
                # 有 data.yaml 说明是检测/分割类数据集，与分类项目冲突
                raise ValueError(
                    "数据集任务不匹配：该数据集为「目标检测/分割」类 YOLO 数据集"
                    "（含 names 的 yaml），当前项目任务为「图像分类」，无法导入。"
                )
            yaml_path, data = yaml_hit
            return self._parse_detect(root, yaml_path, data)

        if self.project_task == "classify":
            return self._parse_classify(root)
        raise ValueError(
            "数据集任务不匹配：未找到含 names 的 YOLO yaml，该目录看起来是"
            "「图像分类」ImageFolder 数据集，当前项目任务不是图像分类，无法导入。"
        )

    @staticmethod
    def _find_names_yaml(root: Path) -> tuple[Path, dict] | None:
        """查找含 ``names`` 的 YOLO yaml。

        优先 ``data.yaml`` / ``dataset.yaml``，否则任选第一个含 names 的 yaml。

        Returns:
            (yaml 路径, yaml 内容)；未找到时返回 None。
        """
        candidates = list(root.glob("*.yaml")) + list(root.glob("*.yml"))
        if not candidates:
            candidates = list(root.rglob("*.yaml")) + list(root.rglob("*.yml"))
        preferred = [
            y for y in candidates if y.name.lower() in ("data.yaml", "dataset.yaml")
        ]
        for candidate in preferred + candidates:
            try:
                data = read_yaml(candidate)
            except Exception:
                continue
            if isinstance(data, dict) and "names" in data:
                if len(candidates) > 1:
                    LOGGER.warning(f"发现多个 yaml，使用 path={candidate}")
                return candidate, data
        return None

    def _parse_detect(
        self,
        root: Path,
        yaml_path: Path,
        data: dict,
    ) -> ParsedDataset:
        """解析检测/分割等 YOLO 数据集。"""
        names_raw = data.get("names", [])
        if isinstance(names_raw, dict):
            classes = [names_raw[k] for k in sorted(names_raw, key=lambda x: int(x))]
        else:
            classes = list(names_raw)
        if not classes:
            raise ValueError(f"yaml 中 names 为空 path={yaml_path}")

        yaml_dir = yaml_path.parent
        items: list[ParsedItem] = []
        for split_key, split_name in (("train", "train"), ("val", "val"), ("validation", "val")):
            if split_key not in data:
                continue
            split_val = data[split_key]
            im_files = self._resolve_split_images(yaml_dir, split_val)
            for im in im_files:
                labels = self._read_yolo_labels(im)
                items.append(ParsedItem(path=im, split=split_name, labels=labels))

        if not items:
            raise ValueError(f"未找到可导入的图像 path={root}")

        return self.finalize(
            ParsedDataset(
                classes=classes, items=items, format=self.format_id, path=str(root),
            ),
            declared_task=self._declared_task(data),
        )

    @staticmethod
    def _declared_task(data: dict) -> str:
        """从 YOLO yaml 读取数据集声明的任务。

        ``kpt_shape`` 存在即关键点数据集；``task`` 字段（Ultralytics 新版
        yaml 会写）直接给出任务名。二者都没有时返回空串，交由几何推断。
        """
        if data.get("kpt_shape"):
            return "pose"
        task = data.get("task")
        if isinstance(task, str) and task.strip():
            return task.strip().lower()
        return ""

    def _parse_classify(self, root: Path) -> ParsedDataset:
        """解析分类 ImageFolder：train/<class>/*.jpg。"""
        train_dir = root / "train"
        val_dir = root / "val" if (root / "val").exists() else root / "validation"
        if not train_dir.is_dir():
            # 可能根目录直接是类别文件夹
            class_dirs = [d for d in root.iterdir() if d.is_dir()]
            if not class_dirs:
                raise ValueError(f"分类数据集缺少 train/ 或类别子目录 path={root}")
            classes = sorted(d.name for d in class_dirs)
            items: list[ParsedItem] = []
            for i, name in enumerate(classes):
                for im in self.collect_images(root / name, recursive=True):
                    items.append(ParsedItem(
                        path=im, split="train", labels=[], class_idx=i,
                    ))
            return self.finalize(ParsedDataset(
                classes=classes, items=items, format=self.format_id, path=str(root),
            ))

        class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
        if not class_dirs:
            raise ValueError(f"分类训练集下无类别子目录 path={train_dir}")
        classes = sorted(d.name for d in class_dirs)
        name_to_idx = {n: i for i, n in enumerate(classes)}

        items = []
        for split_name, split_dir in (("train", train_dir), ("val", val_dir)):
            if not split_dir.is_dir():
                continue
            for d in sorted(split_dir.iterdir()):
                if not d.is_dir():
                    continue
                if d.name not in name_to_idx:
                    LOGGER.warning(f"跳过未知种类目录 name={d.name} path={d}")
                    continue
                idx = name_to_idx[d.name]
                for im in self.collect_images(d, recursive=True):
                    items.append(ParsedItem(
                        path=im, split=split_name, labels=[], class_idx=idx,
                    ))

        if not items:
            raise ValueError(f"未找到可导入的分类图像 path={root}")
        return self.finalize(ParsedDataset(
            classes=classes, items=items, format=self.format_id, path=str(root),
        ))

    def _resolve_split_images(self, yaml_dir: Path, split_val: str | list) -> list[str]:
        """解析 yaml 中 train/val 字段对应的图像列表。"""
        if isinstance(split_val, list):
            files: list[str] = []
            for v in split_val:
                files.extend(self._resolve_split_images(yaml_dir, v))
            return files

        p = Path(str(split_val))
        if not p.is_absolute():
            p = (yaml_dir / p).resolve()
        if p.is_file() and p.suffix.lower() == ".txt":
            return get_im_files(p)
        if p.is_dir():
            return self.collect_images(p, recursive=True)
        # 可能是相对 images 路径
        if p.suffix.lower() in {f".{e}" for e in IMG_FORMATS}:
            return [str(p)] if p.exists() else []
        LOGGER.warning(f"无法解析划分路径 path={p}")
        return []

    @staticmethod
    def _read_yolo_labels(im_file: str) -> list[ParsedLabel]:
        """读取与图像对应的 YOLO txt 标签。"""
        label_file = img2label_paths([im_file])[0]
        rows = read_label_file(label_file)
        labels: list[ParsedLabel] = []
        for row in rows:
            if len(row) < 2:
                continue
            cls_idx = int(row[0])
            coords = [float(x) for x in row[1:]]
            labels.append(ParsedLabel(cls_idx=cls_idx, coords=coords))
        return labels
