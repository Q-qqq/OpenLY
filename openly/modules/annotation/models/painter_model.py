"""画笔模型 —— 标签保存和标注工具辅助逻辑。

无 Qt 依赖。替换旧的 ``AnnotationModel``。
供 ``PainterViewModel`` 使用。
"""

from __future__ import annotations

import copy

import numpy as np

from ultralytics.data.utils import img2label_paths


class PainterModel:
    """画笔数据模型 —— 管理标注标签保存和工具辅助方法。

    与旧的 ``AnnotationModel`` 不同，不持有数据集上下文（classes, task, data）。
    所有需要的上下文信息通过方法参数传入。
    """

    def __init__(self, exp_settings=None) -> None:
        self.exp_settings = exp_settings

    # ═══════════════════════════════════════════════════════
    # 标签保存
    # ═══════════════════════════════════════════════════════

    def save_label(self, img_info: dict, label: dict, task: str = "detect") -> str | None:
        """保存标注标签到文件。

        纯标签写入逻辑。调用方（PainterViewModel）应负责：
        - 节流（debounce）和线程调度
        - 将 no_label 图像移动到训练集
        - 分类任务的数据库更新

        Args:
            img_info: 图像信息字典（含 image_path, width, height）。
            label: 标签字典（含 cls, names, instances）。
            task: 任务类型。

        Returns:
            标签文件路径，或 None。
        """
        cls = label.get("cls")
        if cls == -1:
            return None

        if not label:
            return None

        # 未标注图像应由调用方先移至 train，Model 不处理
        if img_info.get("train_val") == "no_label":
            return None

        cls_name = label["names"][cls] if task == "classify" else ""
        im_file = img_info.get("image_path", "")

        if task != "classify":
            instance = copy.deepcopy(label.get("instances"))
            if instance is not None and len(instance):
                good = instance.remove_zero_area_boxes()
                try:
                    clss = np.array(label["cls"], dtype=np.int32)
                    label["cls"] = clss[good].tolist() if good.size > 0 else []
                except (TypeError, ValueError):
                    label["cls"] = []
            cls = label.get("cls")
            label_file = img2label_paths([im_file])[0]
            if instance is not None:
                try:
                    instance.save(label_file, cls, img_info["width"], img_info["height"])
                except IOError:
                    pass
            return label_file
        else:
            img_info["categories"] = cls_name
            return im_file

    # ═══════════════════════════════════════════════════════
    # 工具辅助方法
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def can_toggle_paint(label: dict | None) -> bool:
        """检查是否可以激活画笔模式。

        Args:
            label: 当前图像的标签字典。
        """
        if label is None:
            return False
        return len(label.get("names", [])) > 0

    @staticmethod
    def build_pred_to_true_label(
        pred_label: dict | None,
        img_shape: tuple,
    ) -> dict | None:
        """构建预测转真实标签所需的数据。

        纯数据变换，不发射信号。

        Args:
            pred_label: 预测标签数据。
            img_shape: 原始图像尺寸 (h, w)。

        Returns:
            load_image 所需的参数，或 None。
        """
        if pred_label is None:
            return None
        pred = copy.deepcopy(pred_label)
        pred["ori_shape"] = img_shape
        return pred

    @staticmethod
    def get_train_val(img_info: dict | None) -> str:
        """获取当前图像的 train/val 状态。

        Args:
            img_info: 图像信息字典。
        """
        if img_info is not None:
            return img_info.get("train_val", "no_label")
        return "no_label"
