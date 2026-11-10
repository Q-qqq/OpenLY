"""OpenLY 标注控件模块 —— 图像标注控件层级。

- ``AnnotationCanvas`` — 画布（从 ``canvas`` 子包导入）
- ``CoordinateTransform`` — 坐标变换

标注工具（DetectTool / SegmentTool 等）请直接从 ``tools`` 导入::

    from openly.modules.annotation.tools import SegmentTool
"""

from openly.ui.widgets.canvas import (
    AnnotationCanvas,
    CoordinateTransform,
)

from openly.ui.widgets.labels import ConfusionMatrixLabel

from openly.ui.widgets.collapsible_box import CollapsibleBox, WheelEventFilter
from openly.ui.widgets.editable_list import EditableListWidget
from openly.ui.widgets.segmented_control import SegmentedControl
from openly.ui.widgets.range_slider import QRangeSlider
from openly.ui.widgets.slider_input import SliderInput
from openly.ui.widgets.toggle_switch import ToggleSwitch

from openly.ui.widgets.geometry import (
    cvImg2Qpix,
    generate_distinct_colors,
    segment2Box,
    segmentArea,
    twoPoints2box,
    distPointToLine,
    judgePointInCircle,
    box2qrect,
)

__all__ = [
    # Canvas
    "AnnotationCanvas",
    "CoordinateTransform",
    # Collapsible box & utilities
    "CollapsibleBox",
    "WheelEventFilter",
    # Editable list
    "EditableListWidget",
    # Segmented control
    "SegmentedControl",
    # Range slider
    "QRangeSlider",
    # Slider + spin composite
    "SliderInput",
    # Toggle switch
    "ToggleSwitch",
    # Labels
    "ConfusionMatrixLabel",
]
