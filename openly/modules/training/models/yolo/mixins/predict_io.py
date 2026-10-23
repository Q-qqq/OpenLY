"""YoloModel 预测 I/O —— 预测源、结果转标签、pred_cls 收集。"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.Pathes import PATHES


class YoloPredictIoMixin:
    """预测图像收集与 ultralytics Results → 标签文件。"""

    def _resolve_predict_source(self, source_key: str) -> list[str]:
        """根据预测源选项从数据集中收集图像路径。

        Args:
            source_key: 预测源选项（train/val/not_train/all）。

        Returns:
            排序后的图像路径列表。
        """
        from openly.share import IMG_FORMATS

        dataset_dir = PATHES.get_dataset_dir()
        splits: list[str] = []

        if source_key == "train":
            splits = ["train"]
        elif source_key == "val":
            splits = ["val"]
        elif source_key == "not_train":
            splits = ["val"]
        elif source_key == "all":
            splits = ["train", "val"]

        img_paths: list[str] = []
        for split in splits:
            split_dir = dataset_dir / split
            # YOLO 布局优先只扫 images/，避免 semantic 的 masks/*.png
            # 被当成预测源（同 stem 会覆盖预测记录）
            images_dir = split_dir / "images"
            search_dir = images_dir if images_dir.is_dir() else split_dir
            if search_dir.exists():
                for ext in IMG_FORMATS:
                    img_paths.extend(
                        glob_module.glob(
                            str(search_dir / "**" / f"*.{ext}"), recursive=True,
                        ),
                    )
            else:
                LOGGER.warning(f"数据集分片目录不存在 split={split} path={split_dir}")

        if not img_paths:
            LOGGER.warning(
                f"所选预测数据集为空 source={source_key} "
                f"dataset_dir={dataset_dir} splits={splits}"
            )

        return sorted(img_paths)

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
