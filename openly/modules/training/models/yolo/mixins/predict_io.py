"""YoloModel 预测 I/O —— 预测源、结果转标签、pred_cls 收集。"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.Pathes import PATHES


# 分片目录下这些子目录不是预测图像来源（语义掩膜、YOLO 标签）
_NON_IMAGE_DIRS = frozenset({"masks", "labels"})

# ``split`` 别名：磁盘上可能来自外部导入的 ``validation/``
_SPLIT_ALIASES = {"val": ("val", "validation")}


def _resolve_split_dir(dataset_dir: Path, split: str) -> Path:
    """解析分片目录，兼容 ``val`` 的 ``validation/`` 别名。"""
    for name in _SPLIT_ALIASES.get(split, (split,)):
        candidate = dataset_dir / name
        if candidate.is_dir():
            return candidate
    return dataset_dir / split


def collect_dataset_images(splits: list[str]) -> list[tuple[str, str]]:
    """收集数据集分片中的图像。

    优先扫描 ``images/``，避免语义分割的 ``masks/*.png`` 被当成图像。
    分类任务没有 ``images/``，回退到分片目录递归，此时会跳过 ``masks``
    与 ``labels`` 子目录。

    Args:
        splits: 分片名，如 ``train`` / ``val`` / ``not_train``。

    Returns:
        ``(绝对路径, split)`` 列表，按路径排序。同一路径只保留一次。
    """
    from openly.share import IMG_FORMATS

    dataset_dir = PATHES.get_dataset_dir()
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for split in splits:
        split_dir = _resolve_split_dir(dataset_dir, split)
        if not split_dir.exists():
            LOGGER.warning(f"数据集分片目录不存在 split={split} path={dataset_dir / split}")
            continue
        images_dir = split_dir / "images"
        search_dir = images_dir if images_dir.is_dir() else split_dir
        for ext in IMG_FORMATS:
            for path in glob_module.glob(
                str(search_dir / "**" / f"*.{ext}"), recursive=True,
            ):
                rel_dirs = Path(path).relative_to(search_dir).parts[:-1]
                if _NON_IMAGE_DIRS.intersection(rel_dirs):
                    continue
                if path in seen:
                    continue
                seen.add(path)
                found.append((path, split))
    found.sort(key=lambda item: item[0])
    return found


class YoloPredictIoMixin:
    """预测图像收集与 ultralytics Results → 标签文件。"""

    def _resolve_predict_source(self, source_key: str) -> list[str]:
        """根据预测源选项从数据集中收集图像路径。

        Args:
            source_key: 预测源选项（train/val/not_train/all）。

        Returns:
            排序后的图像路径列表。
        """
        dataset_dir = PATHES.get_dataset_dir()
        splits: list[str] = []

        if source_key == "train":
            splits = ["train"]
        elif source_key == "val":
            splits = ["val"]
        elif source_key == "not_train":
            splits = ["not_train"]
        elif source_key == "all":
            splits = ["train", "val", "not_train"]

        found = collect_dataset_images(splits)
        if not found:
            LOGGER.warning(
                f"所选预测数据集为空 source={source_key} "
                f"dataset_dir={dataset_dir} splits={splits}"
            )
        return [path for path, _split in found]

    def _results2labels(
        self,
        results: Any,
        source: str | list[str],
    ) -> list[str]:
        """将 ultralytics 预测结果转换为标签格式并缓存到 ``pred_labels``。

        Args:
            results: ultralytics Results 生成器。
            source: 图像源路径列表。

        Returns:
            已预测的图像路径列表。
        """
        predict_ims = []
        source_list = source if isinstance(source, (list, tuple)) else [source]

        for i, result in enumerate(results):
            if self._stop_requested:
                break
            # 清单加载会排序，结果路径以 Results.path 为准，不能按输入列表下标对齐
            result_path = str(getattr(result, "path", "") or "")
            if result_path and Path(result_path).is_file():
                img_path = result_path
            elif i < len(source_list):
                img_path = source_list[i]
            else:
                img_path = result_path

            self.predict_image_started.emit(i, img_path)

            pred = self._hook_extract_prediction(result)
            pred.im_file = img_path

            self._hook_cache_pred_label(pred)
            self._collect_pred_cls(img_path, result)

            predict_ims.append(img_path)
            self.predict_image_finished.emit(i, img_path, result)

        return predict_ims

    def _collect_pred_cls(self, img_path: str, result: Any) -> None:
        """从预测结果中提取 per-image pred_cls 并合并进 self.pred_labels。

        Args:
            img_path: 图像文件路径。
            result: ultralytics Results 对象。
        """
        if result.boxes is None:
            return
        cls_tensor = getattr(result.boxes, "cls", None)
        if cls_tensor is None or not len(cls_tensor):
            return
        unique_cls = cls_tensor.unique().cpu().int().tolist()
        im_name = Path(img_path).name
        entry = self.pred_labels.setdefault(im_name, {})
        entry["pred_cls"] = ",".join(str(c) for c in sorted(unique_cls)) + ","
        entry.setdefault("task", getattr(self, "_predict_task", ""))
        entry.setdefault("yolo_lines", None)
        entry.setdefault("classify", None)

    def _prepare_yoloe_prompts(self, model: Any, *, imgsz: Any, device: Any) -> None:
        """给未融合的 YOLOE 写入文本或视觉类别嵌入。

        已融合（``lrpc``）的权重不再接受示例。文本用数据集类别名；
        视觉只用 ``yoloe_refer_images`` 里选中的图。

        Args:
            model: 已加载的 YOLOE 实例。
            imgsz: 与本次预测相同的输入尺寸。
            device: 预测设备。空字符串表示交给 ultralytics 选择。

        Raises:
            ValueError: 类别名为空，或视觉示例没有可用标注框。
        """
        if _yoloe_is_prompt_free(model):
            LOGGER.info("YOLOE 权重已融合为免提示模型，跳过示例嵌入")
            return

        names = _dataset_class_names()
        if not names:
            raise ValueError("YOLOE 示例失败，数据集类别名称为空")

        mode = str(getattr(self, "yoloe_prompt_mode", None) or self.params.get("yoloe_prompt", "text") or "text")
        if mode == "visual":
            paths = [str(path) for path in getattr(self, "yoloe_refer_images", []) or []]
            if not paths:
                raise ValueError("YOLOE 视觉示例失败，选中的图像为空")
            embeddings = self._visual_prompt_embeddings(model, names, paths, imgsz, device)
            model.set_classes(names, embeddings)
            LOGGER.info(f"YOLOE 视觉示例已写入 classes={len(names)} images={len(paths)}")
            return

        model.set_classes(names)
        LOGGER.info(f"YOLOE 文本示例已写入 classes={len(names)}")

    def _visual_prompt_embeddings(
        self,
        model: Any,
        names: list[str],
        paths: list[str],
        imgsz: Any,
        device: Any,
    ) -> Any:
        """按类别平均选中图像的视觉嵌入。

        每张图上同一类别的框合成一个通道，多张图再取平均并做 L2 归一化。
        没有示例的类别保持零向量。

        Args:
            model: YOLOE 实例。
            names: 与类别 id 对齐的名称。
            paths: 用户选中的图像路径。
            imgsz: 视觉嵌入提取使用的输入尺寸。
            device: 推理设备。

        Returns:
            形状 ``(1, nc, embed)`` 的嵌入。

        Raises:
            ValueError: 选中图像里没有任何可用标注框。
        """
        import torch
        import torch.nn.functional as F
        from ultralytics.models.yolo.yoloe.predict import (
            YOLOEVPDetectPredictor,
            YOLOEVPSegPredictor,
        )

        nc = len(names)
        head = _yoloe_head(model)
        embed = int(getattr(head, "embed", 0) or 0)
        if embed <= 0:
            raise ValueError("YOLOE 视觉示例失败，模型没有视觉嵌入维度")

        task = str(getattr(model, "task", "detect") or "detect")
        predictor_cls = YOLOEVPSegPredictor if task == "segment" else YOLOEVPDetectPredictor
        overrides: dict[str, Any] = {
            "task": task,
            "mode": "predict",
            "save": False,
            "batch": 1,
            "verbose": False,
            "imgsz": imgsz,
        }
        if device:
            overrides["device"] = device
        predictor = predictor_cls(overrides=overrides, _callbacks=getattr(model, "callbacks", None))
        predictor.setup_model(model=model.model, verbose=False)

        total = torch.zeros(nc, embed)
        counts = torch.zeros(nc)
        used = 0
        for path in paths:
            boxes, classes = _label_boxes(path, nc)
            if boxes is None:
                LOGGER.warning(f"示例图像无法读取 file={path}，跳过")
                continue
            if len(boxes) == 0:
                LOGGER.warning(f"示例图像没有可用标注框 file={Path(path).name}，跳过")
                continue
            try:
                predictor.set_prompts({
                    "bboxes": boxes,
                    "cls": classes,
                })
                visual = predictor.get_vpe(path)
            except Exception:
                LOGGER.exception(f"提取视觉示例失败 file={path}")
                continue
            row = visual[0] if getattr(visual, "ndim", 0) == 3 else visual
            unique = sorted({int(c) for c in classes.tolist()})
            if getattr(row, "ndim", 0) != 2 or row.shape[0] != len(unique):
                LOGGER.warning(
                    f"视觉嵌入与类别数不一致 file={Path(path).name} "
                    f"embed_n={getattr(row, 'shape', None)} classes={unique}"
                )
                continue
            if total.device != row.device or total.dtype != row.dtype:
                total = total.to(device=row.device, dtype=row.dtype)
                counts = counts.to(device=row.device)
            for index, cls_id in enumerate(unique):
                total[cls_id] = total[cls_id] + row[index]
                counts[cls_id] = counts[cls_id] + 1
            used += 1

        if used == 0 or int(counts.sum().item()) == 0:
            raise ValueError("YOLOE 视觉示例失败，选中的图像为空或没有标注框")

        valid = counts > 0
        total[valid] = total[valid] / counts[valid].unsqueeze(-1)
        total[valid] = F.normalize(total[valid], dim=-1, p=2)
        total[~valid] = 0
        missing = [names[i] for i in range(nc) if float(counts[i]) == 0]
        if missing:
            LOGGER.warning(f"部分类别没有视觉示例 classes={missing}")
        return total.unsqueeze(0)


def _dataset_class_names() -> list[str]:
    """读取数据集类别名。dict 按类别 id 排序。"""
    from openly.share.file_io import read_yaml

    path = PATHES.get_dataset_yaml_path()
    if not path.exists():
        LOGGER.warning(f"数据集 yaml 不存在 path={path}，类别名为空")
        return []
    try:
        data = read_yaml(path) or {}
    except Exception:
        LOGGER.exception(f"读取数据集类别失败 path={path}")
        return []
    names = data.get("names", [])
    if isinstance(names, dict):
        def _key(item: object) -> int:
            try:
                return int(item)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return 0
        return [str(names[key]) for key in sorted(names, key=_key)]
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return []


def _yoloe_head(model: Any) -> Any:
    """YOLOE 检测头。结构不符时返回 None。"""
    network = getattr(model, "model", None)
    layers = getattr(network, "model", None)
    if not layers:
        return None
    return layers[-1]


def _yoloe_is_prompt_free(model: Any) -> bool:
    """检测头已换成融合分类层时不再接受文本或视觉示例。"""
    head = _yoloe_head(model)
    return head is not None and hasattr(head, "lrpc")


def _label_boxes(path: str, nc: int) -> tuple[Any, Any]:
    """读取一张图的真实框，转成像素 xyxy 和类别 id。

    5 列检测行按 xywh 解释，更长的偶数坐标按多边形外接框解释。
    超出类别数的框被跳过。

    Args:
        path: 图像路径。
        nc: 数据集类别数。

    Returns:
        ``(bboxes, cls)``。图像无法读取时为 ``(None, None)``。
        没有可用框时两个数组长度都是 0。
    """
    import cv2
    import numpy as np
    from openly.share.ops.labels import img2label_paths, read_label_file

    image = cv2.imread(path)
    if image is None:
        return None, None
    height, width = image.shape[:2]
    rows = read_label_file(img2label_paths([path])[0])
    boxes: list[list[float]] = []
    classes: list[int] = []
    for row in rows:
        parsed = _row_to_xyxy(row, width, height)
        if parsed is None:
            continue
        cls_id, xyxy = parsed
        if cls_id < 0 or cls_id >= nc:
            LOGGER.warning(f"示例框类别超出范围 cls={cls_id} file={Path(path).name}，跳过")
            continue
        boxes.append(xyxy)
        classes.append(cls_id)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=np.int64)


def _row_to_xyxy(row: Any, width: int, height: int) -> tuple[int, list[float]] | None:
    """一行归一化标签转像素 xyxy。"""
    if len(row) < 5:
        return None
    cls_id = int(row[0])
    coords = row[1:]
    if len(coords) == 4:
        cx, cy, bw, bh = (float(value) for value in coords)
        return cls_id, [
            (cx - bw / 2) * width,
            (cy - bh / 2) * height,
            (cx + bw / 2) * width,
            (cy + bh / 2) * height,
        ]
    if len(coords) >= 6 and len(coords) % 2 == 0:
        points = coords.reshape(-1, 2)
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        return cls_id, [float(x1) * width, float(y1) * height, float(x2) * width, float(y2) * height]
    return None
