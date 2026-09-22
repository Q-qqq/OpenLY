"""YOLO 旋转框（OBB）训练器。

重写预测结果提取钩子以处理旋转框数据（使用 obb 字段而非 boxes）。
"""

from __future__ import annotations

from openly.share.datamodel.AnnotationInstances import AnnotationInstances

from openly.modules.training.models.yolo.taskmodels.yolo_detect import YoloDetect


class YoloOBB(YoloDetect):
    """YOLO 旋转框（OBB）训练器。

    OBB 任务使用旋转边界框，预测时从 result.obb 字段提取数据。
    """

    def _hook_extract_prediction(self, result) -> AnnotationInstances:
        """从预测结果中提取旋转框（OBB）数据。"""
        obbs = result.obb.xyxyxyxyn if result.obb is not None else None
        if obbs is None:
            raise SyntaxError("预测结果中无旋转框数据")

        return AnnotationInstances(
            obbs=AnnotationInstances._array_to_obbs(
                obbs, cls=result.obb.cls, conf=result.obb.conf,
            ),
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _hook_supports_sahi(self) -> bool:
        """OBB 任务不支持 SAHI 切片。"""
        return False
