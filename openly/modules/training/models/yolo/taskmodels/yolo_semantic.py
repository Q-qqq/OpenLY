"""YOLO 语义分割训练器。

语义分割与实例分割共享多边形标注格式（.txt），差异在于：
- 训练/验证启动时把 .txt 栅格化为 PNG 掩膜（background=0、普通类=类别索引、ignore=255）
- 训练数据为掩膜数据集（``SemanticDataset``，vendored），预测结果只有语义掩膜（无 boxes）
"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from typing import Any

import numpy as np

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.file_io import read_yaml, write_yaml
from openly.share.ops.labels import img2label_paths, read_label_file

from openly.modules.training.models.yolo.taskmodels.yolo_segment import YoloSegment


def rasterize_semantic_masks(im_files: list[str], ignore_class: int) -> int:
    """将 segment 格式 .txt 多边形栅格化为语义掩膜 PNG。

    掩膜编码：background=0、普通类=类别索引、ignore=255、未覆盖=0。
    绘制顺序：先 ignore（255）再普通类（索引）→ 重叠时普通类优先；
    background 多边形不绘制（初始值即 0，优先级最低）。
    无 .txt 标签的图像跳过（vendored ``verify_image_mask`` 在缓存阶段过滤）。

    Args:
        im_files: 图像文件路径列表。
        ignore_class: ignore 类的类别索引（掩膜中映射为 255）。

    Returns:
        生成的掩膜数量。
    """
    import cv2
    from PIL import Image

    count = 0
    for im_file in im_files:
        label_file = img2label_paths([im_file])[0]
        lb = read_label_file(label_file)
        if not lb:
            # 无标签图像不生成掩膜，由 vendored 缓存阶段过滤
            continue
        try:
            with Image.open(im_file) as img:
                w, h = img.size
            scale = np.array([w, h], dtype=np.float32)
            mask = np.zeros((h, w), dtype=np.uint8)  # 初始 = background(0)

            ignore_polys: list[np.ndarray] = []
            fg_polys: list[tuple[np.ndarray, int]] = []
            for row in lb:
                cls = int(row[0])
                if cls == 0:
                    continue  # background 多边形不绘制（优先级最低）
                pts = row[1:].reshape(-1, 2) * scale
                if cls == ignore_class:
                    ignore_polys.append(pts)
                else:
                    fg_polys.append((pts, cls))

            # 先 ignore（255）再普通类（索引）→ 重叠时普通类优先
            if ignore_polys:
                cv2.fillPoly(mask, [p.astype(np.int32) for p in ignore_polys], 255)
            for pts, cls in fg_polys:
                cv2.fillPoly(mask, [pts.astype(np.int32)], cls)

            mask_file = img2label_paths([im_file], label_dir="masks", suffix=".png")[0]
            Path(mask_file).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(mask_file, mask)
            count += 1
        except Exception:
            LOGGER.exception(f"栅格化语义掩膜失败 file={im_file}")
    return count


class YoloSemantic(YoloSegment):
    """YOLO 语义分割训练器。

    训练/验证前自动把 .txt 多边形转换为 PNG 掩膜并生成训练专用
    ``.dataset_semantic.yaml``（names 去掉 ignore、追加 ``masks_dir``），
    预测结果无 boxes，仅提取掩膜类别用于 pred_cls 筛选。
    """

    def _hook_ensure_semantic_masks(self, data_yaml: str) -> str:
        """生成语义掩膜与训练专用 yaml，返回训练数据路径。

        此时 ``_hook_resolve_data_path`` 已把 dataset.yaml 的 train/val
        相对路径修正并写回；基于修正后的数据构造掩膜与语义 yaml。
        训练期验证集对齐由 ``_cb_pretrain_routine_start`` 按 ``args.split`` 处理。
        ignore 恒在 names 最后，去掉它不影响普通类索引 → 训练索引 = 项目索引。
        background 始终保留为类别 0。

        Args:
            data_yaml: 项目 dataset.yaml 路径（或切片 yaml 路径）。

        Returns:
            语义训练数据 yaml 路径（``.dataset_semantic.yaml``）。
        """
        from openly.share import IMG_FORMATS

        data = read_yaml(data_yaml)
        raw_names = data.get("names", [])
        names = list(raw_names.values()) if isinstance(raw_names, dict) else list(raw_names)
        if len(names) < 2:
            LOGGER.warning(f"语义训练需至少 background 与 ignore 两个种类 path={data_yaml}")
            return data_yaml

        ignore_idx = len(names) - 1
        train_names = names[:-1]  # 去掉 ignore，保留 background

        # ── 扫描 train/val 图像 ──
        base = Path(data_yaml).parent
        im_files: list[str] = []
        for split in ("train", "val"):
            imgs_dir = base / split / "images"
            if imgs_dir.exists():
                for ext in IMG_FORMATS:
                    im_files.extend(
                        glob_module.glob(str(imgs_dir / "**" / f"*.{ext}"), recursive=True),
                    )
            else:
                LOGGER.warning(f"语义数据集分片目录不存在 split={split} path={imgs_dir}")

        count = rasterize_semantic_masks(im_files, ignore_class=ignore_idx)

        # ── 写训练专用 yaml（点开头命名，避免 glob 干扰外部数据集解析）──
        # 不写 path 字段：ultralytics 回退到 yaml 所在目录（与 _hook_resolve_data_path 一致）
        sem_yaml = base / ".dataset_semantic.yaml"
        sem_data = {
            "train": data.get("train", "train/images"),
            "val": data.get("val", "val/images"),
            "names": {i: name for i, name in enumerate(train_names)},
            "nc": len(train_names),
            "masks_dir": "masks",
        }
        try:
            write_yaml(sem_yaml, sem_data)
        except Exception:
            LOGGER.exception(f"写入语义训练 yaml 失败 path={sem_yaml}")

        LOGGER.info(
            f"语义分割自动生成掩膜完成 count={count} nc={len(train_names)} "
            f"names={train_names} data={sem_yaml}"
        )
        return str(sem_yaml)

    def _hook_extract_prediction(self, result) -> AnnotationInstances:
        """将语义掩膜转为多边形，供标注面板 P 按钮绘制。

        语义预测只有 ``semantic_mask``（无 boxes/masks），需按类别找轮廓
        并写成与真值相同的 YOLO segment ``.txt``，否则 ``get_pred_label``
        读到空文件，P 按钮无内容可画。
        """
        mask = getattr(result, "semantic_mask", None)
        if mask is None:
            return super()._hook_extract_prediction(result)

        import cv2

        arr = mask.data
        if hasattr(arr, "cpu"):
            arr = arr.cpu().numpy()
        else:
            arr = np.asarray(arr)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h <= 0 or w <= 0:
            return AnnotationInstances(
                normalized=True,
                ori_shape=result.orig_shape,
                im_file=result.path,
            )

        polys: list[np.ndarray] = []
        clses: list[int] = []
        confs: list[float] = []
        for cls_id in sorted(int(v) for v in np.unique(arr)):
            if cls_id in (0, 255):
                continue  # background / ignore 不写入预测标签
            binary = (arr == cls_id).astype(np.uint8)
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            )
            for cnt in contours:
                if len(cnt) < 3:
                    continue
                pts = cnt.reshape(-1, 2).astype(np.float32)
                pts[:, 0] /= w
                pts[:, 1] /= h
                polys.append(pts)
                clses.append(cls_id)
                # 语义无逐实例置信度；写 1.0 以便 get_yolo_data 追加 conf，
                # 与 SegmentTaskModel._read_label(pred=True) 的末列约定一致
                confs.append(1.0)

        segments = (
            AnnotationInstances._array_to_segments(polys, cls=clses, conf=confs)
            if polys else None
        )
        return AnnotationInstances(
            segments=segments,
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _collect_pred_cls(self, img_path: str, result) -> None:
        """语义结果：掩膜唯一像素值排除 background(0) 与 ignore(255)。

        ``result.semantic_mask`` 为 ``SemanticMask`` 包装对象，
        ``.cpu()`` / ``.numpy()`` 仍返回包装器，须取 ``.data``。
        """
        mask = getattr(result, "semantic_mask", None)
        if mask is None:
            return super()._collect_pred_cls(img_path, result)
        arr = mask.data
        if hasattr(arr, "cpu"):
            arr = arr.cpu().numpy()
        else:
            arr = np.asarray(arr)
        unique = {int(v) for v in np.unique(arr)}
        keep = sorted(v for v in unique if v not in (0, 255))
        if not keep:
            return
        im_name = Path(img_path).name
        entry = self.pred_labels.setdefault(im_name, {})
        entry["pred_cls"] = ",".join(str(c) for c in keep) + ","
        entry.setdefault("task", getattr(self, "_predict_task", "semantic"))
        entry.setdefault("yolo_lines", None)
        entry.setdefault("classify", None)

    def _hook_supports_sahi(self) -> bool:
        """语义分割支持在线切片（掩膜裁切 + class map 拼回原图）。"""
        return True

    def _hook_engine_overrides(self, mode: str) -> dict[str, Any]:
        """``slice=True`` 时注入语义在线切片引擎。

        Args:
            mode: ``train`` / ``val`` / ``predict``。

        Returns:
            传给 ultralytics 的自定义类字典。
        """
        if not self.params.get("slice", False) or not self._hook_supports_sahi():
            return {}
        from openly.modules.training.models.yolo.slice_semantic import (
            SliceSemanticPredictor,
            SliceSemanticTrainer,
            SliceSemanticValidator,
        )

        if mode == "train":
            return {"trainer": SliceSemanticTrainer}
        if mode == "val":
            return {"validator": SliceSemanticValidator}
        if mode == "predict":
            return {"predictor": SliceSemanticPredictor}
        return {}
