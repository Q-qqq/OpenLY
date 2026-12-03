"""PNG 掩码格式外部数据集解析器。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.types import (
    ParsedDataset,
    ParsedItem,
    ParsedLabel,
)
from openly.share import LOGGER


def _mask2segments(mask: np.ndarray) -> list[np.ndarray]:
    """将二值掩码转换为多边形线段列表。"""
    segments: list[np.ndarray] = []
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        if len(contour) > 3:
            segments.append(contour.reshape(-1).astype("float32"))
    return segments


class PngParser(BaseDatasetParser):
    """解析按种类分子目录的 PNG 分割掩码数据集。

    期望结构::

        root/
          train/          # 或直接是种类目录
            class_a/*.png + 原图
            class_b/...
          val/  (可选)
    """

    format_id = "png"
    supported_tasks = frozenset({"segment", "yoloe", "semantic"})

    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析 PNG 掩码数据集。

        Args:
            dataset_path: 掩码数据集根路径。

        Returns:
            ``ParsedDataset``。
        """
        self.check_task_compatible()
        root = Path(dataset_path).resolve()
        if not root.is_dir():
            raise ValueError(f"路径不存在或不是目录：{root}")

        train_root = root / "train" if (root / "train").is_dir() else root
        val_root = root / "val" if (root / "val").is_dir() else (
            root / "validation" if (root / "validation").is_dir() else None
        )

        class_dirs = [d for d in train_root.iterdir() if d.is_dir()]
        if not class_dirs:
            raise ValueError(f"PNG 数据集下无种类子目录 path={train_root}")
        classes = sorted(d.name for d in class_dirs)
        name_to_idx = {n: i for i, n in enumerate(classes)}

        items: list[ParsedItem] = []
        items.extend(self._parse_split(train_root, "train", name_to_idx))
        if val_root is not None:
            items.extend(self._parse_split(val_root, "val", name_to_idx))

        if not items:
            raise ValueError(f"PNG 数据集中未找到可导入图像 path={root}")
        return self.finalize(ParsedDataset(
            classes=classes, items=items, format=self.format_id, path=str(root),
        ))

    def _parse_split(
        self,
        split_root: Path,
        split: str,
        name_to_idx: dict[str, int],
    ) -> list[ParsedItem]:
        """解析一个划分下的各类掩码。"""
        items: list[ParsedItem] = []
        # 按图像 stem 聚合（一张图可能有多个种类掩码）
        by_stem: dict[str, ParsedItem] = {}

        for cls_name, cls_idx in name_to_idx.items():
            cls_dir = split_root / cls_name
            if not cls_dir.is_dir():
                continue
            mask_files = sorted(cls_dir.rglob("*.png"))
            for mask_p in mask_files:
                # 原图：同 stem 的 jpg/jpeg 等
                ori = self._find_original(mask_p)
                if ori is None:
                    LOGGER.warning(f"找不到与掩码对应的原图 mask={mask_p}")
                    continue
                key = str(ori.resolve())
                if key not in by_stem:
                    by_stem[key] = ParsedItem(path=key, split=split, labels=[])

                labels = self._mask_to_labels(mask_p, cls_idx)
                by_stem[key].labels.extend(labels)

        items.extend(by_stem.values())
        return items

    @staticmethod
    def _find_original(mask_p: Path) -> Path | None:
        """在同目录查找与掩码同名的原图。"""
        for ext in (".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".png"):
            # 跳过自身若只有 png 掩码无原图；优先非 png
            candidate = mask_p.with_suffix(ext)
            if candidate.exists() and candidate != mask_p:
                return candidate
        # 允许同名 png 作为原图（少见）
        if mask_p.exists():
            # 若目录中有 *_mask.png / mask_*.png 规则太复杂，回退：找同 stem 其他扩展
            pass
        return None

    @staticmethod
    def _mask_to_labels(mask_p: Path, cls_idx: int) -> list[ParsedLabel]:
        """将二值掩码转为归一化 polygon 标签。"""
        try:
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        except Exception:
            LOGGER.exception(f"读取掩码失败 path={mask_p}")
            return []
        if mask is None:
            return []
        h, w = mask.shape[:2]
        if h == 0 or w == 0:
            return []
        binary = (mask > 0).astype(np.uint8) * 255
        segments = _mask2segments(binary)
        labels: list[ParsedLabel] = []
        for seg in segments:
            coords = seg.astype(np.float32).tolist()
            # 像素 → 归一化
            for i in range(0, len(coords), 2):
                coords[i] /= w
                coords[i + 1] /= h
            if len(coords) >= 6:
                labels.append(ParsedLabel(cls_idx=cls_idx, coords=coords))
        return labels
