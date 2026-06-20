"""Canvas 标注架构 —— 组合替代继承、Strategy 替代模板方法。

核心类::

    from openly.ui.widgets.canvas import (
        AnnotationCanvas,       # 唯一 QLabel，负责图像显示 + 缩放/平移
        BaseTool,               # 工具抽象基类（纯接口）
        AnnotationTool,         # 工具实现类（QObject + Signal + Instances + State）
        DetectTool,             # 目标检测标注 Tool
        SegmentTool,            # 分割标注 Tool（含钢笔/铅笔/快速选区）
        KeypointTool,           # 关键点标注 Tool
        ObbTool,                # 定向框标注 Tool
        ClassifyTool,           # 分类标注 Tool
        CoordinateTransform,    # pix ↔ label 坐标映射
        BaseTool,               # 工具抽象基类（纯接口）
        FastSelectMixin,        # 快速选区 Mixin（阈值/泛洪填充，发射 Create_Select_Signal）
        PencilMixin,            # 掩膜笔刷 Mixin（add/erase）
    )

使用方式::

    canvas = AnnotationCanvas(parent)
    tool = SegmentTool()
    canvas.set_tool(tool)
    canvas.load_image("image.jpg")
    tool.load_instances(true_instances, pred_instances, im_file="image.jpg")
    tool.Change_Label_Signal.connect(on_label_changed)
"""

from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.ui.widgets.canvas.tool_base import BaseTool
from openly.ui.widgets.canvas.canvas import AnnotationCanvas

__all__ = [
    "CoordinateTransform",
    "BaseTool",
    "AnnotationCanvas",
]
