"""标注标签数据模型。"""

from typing import Dict, List, Union, Optional
from openly.share.datamodel.instances import QInstances


class AnnotationLabel:
    """标注标签数据结构。
    
    用于统一描述不同任务类型（detect、segment、classify、obb、keypoints）的标签数据。
    
    Attributes:
        instances: 实例数据（包含 bboxes、segments、keypoints 等）
        cls: 类别ID（单个或列表）
        names: 类别名称映射 {ID: "class_name"}
        ori_shape: 原始图像尺寸 (height, width)
        conf: 置信度评分（预测标签）
        nkpt: 关键点数量（仅 keypoints 任务）
        ndim: 关键点维度（2 或 3，仅 keypoints 任务）
    """

    def __init__(
        self,
        instances: Optional[QInstances] = None,
        cls: Union[int, List[int], None] = None,
        names: Optional[Dict[int, str]] = None,
        ori_shape: Optional[tuple] = None,
        conf: Optional[float] = None,
        nkpt: Optional[int] = None,
        ndim: Optional[int] = None,
    ):
        """初始化标注标签。
        
        Args:
            instances: 实例对象（QInstances、Instances 等）
            cls: 类别ID（单个或列表）
            names: 类别名称映射
            ori_shape: 原始图像尺寸 (height, width)
            conf: 置信度评分
            nkpt: 关键点数量
            ndim: 关键点维度
        """
        self.instances = instances
        self.cls = cls if cls is not None else []
        self.names = names if names is not None else {}
        self.ori_shape = ori_shape
        self.conf = conf
        self.nkpt = nkpt
        self.ndim = ndim

    def to_dict(self) -> dict:
        """转换为字典格式。"""
        return {
            "instances": self.instances,
            "cls": self.cls,
            "names": self.names,
            "ori_shape": self.ori_shape,
            "conf": self.conf,
            "nkpt": self.nkpt,
            "ndim": self.ndim,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AnnotationLabel":
        """从字典创建标注标签。"""
        return cls(
            instances=data.get("instances"),
            cls=data.get("cls"),
            names=data.get("names"),
            ori_shape=data.get("ori_shape"),
            conf=data.get("conf"),
            nkpt=data.get("nkpt"),
            ndim=data.get("ndim"),
        )

    def __repr__(self) -> str:
        """字符串表示。"""
        return (
            f"AnnotationLabel("
            f"cls={self.cls}, "
            f"names_count={len(self.names)}, "
            f"ori_shape={self.ori_shape}, "
            f"nkpt={self.nkpt}, "
            f"ndim={self.ndim}"
            ")"
        )
