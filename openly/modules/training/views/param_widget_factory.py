"""参数控件工厂 —— 根据 ParamDef 创建对应的 Qt 控件。

使用注册表模式，新增控件类型只需注册 creator 函数，
无需修改工厂代码。与 ``ParamSchemaDialog`` 解耦。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from openly.modules.training.contracts.param_schema import ParamDef
from openly.ui.widgets.slider_input import SliderInput
from openly.ui.widgets.toggle_switch import ToggleSwitch


# ═══════════════════════════════════════════════════════
# WidgetType 枚举
# ═══════════════════════════════════════════════════════

class WidgetType(Enum):
    """参数对应的 Qt 控件类型。

    替代原来的字符串魔法值，拼写错误在构造函数中立即报错。
    支持从旧格式字符串自动映射。
    """

    CHECK_BOX = "QCheckBox"  # 兼容旧字符串，from_string 映射到 TOGGLE_SWITCH
    TOGGLE_SWITCH = "ToggleSwitch"
    COMBO_BOX = "QComboBox"
    SPIN_BOX = "QSpinBox"
    DOUBLE_SPIN_BOX = "QDoubleSpinBox"
    SLIDER = "SliderInput"
    LINE_EDIT = "QLineEdit"
    FILE_BROWSER = "FileBrowser"  # LineEdit + Browse 按钮组合

    @classmethod
    def from_string(cls, value: str) -> WidgetType:
        """从旧格式字符串解析 WidgetType。

        Args:
            value: 控件类型字符串（如 "QComboBox"、"QCheckBox"…）。

        Returns:
            对应的 WidgetType 枚举成员。

        Raises:
            ValueError: 未知的控件类型字符串。
        """
        # 旧 QCheckBox 一律映射为自定义开关
        if value == "QCheckBox":
            return cls.TOGGLE_SWITCH
        for member in cls:
            if member.value == value:
                return member
        raise ValueError(f"未知的控件类型: {value!r}")


# ═══════════════════════════════════════════════════════
# ParamWidgetFactory
# ═══════════════════════════════════════════════════════

# 控件创建函数的类型别名
_WidgetCreator = Callable[[ParamDef, Callable[[str, Any, str], None]], QWidget]


class ParamWidgetFactory:
    """根据 ``ParamDef`` 创建对应的 Qt 控件并绑定变更回调。

    注册表模式：每种 WidgetType 对应一个 creator 函数。
    新增控件类型只需在构造时注册新的 creator。

    使用示例::

        factory = ParamWidgetFactory()

        def on_change(key, value, param_type):
            print(f"{key} changed to {value}")

        widget = factory.create(epochs_param, on_change)
        layout.addWidget(widget)
    """

    def __init__(self) -> None:
        """初始化工厂，注册所有内置控件 creator。"""
        self._creators: dict[WidgetType, _WidgetCreator] = {
            WidgetType.CHECK_BOX: self._create_toggle_switch,  # 兼容旧枚举
            WidgetType.TOGGLE_SWITCH: self._create_toggle_switch,
            WidgetType.COMBO_BOX: self._create_combobox,
            WidgetType.SPIN_BOX: self._create_spinbox,
            WidgetType.DOUBLE_SPIN_BOX: self._create_double_spinbox,
            WidgetType.SLIDER: self._create_slider,
            WidgetType.LINE_EDIT: self._create_line_edit,
            WidgetType.FILE_BROWSER: self._create_file_browser,
        }

    def register(self, wt: WidgetType, creator: _WidgetCreator) -> None:
        """注册自定义控件类型。

        Args:
            wt: 控件类型枚举。
            creator: 创建函数，签名为 (ParamDef, on_change) → QWidget。
        """
        self._creators[wt] = creator

    def create(
        self,
        param: ParamDef,
        on_change: Callable[[str, Any, str], None],
    ) -> QWidget:
        """根据 ParamDef 创建控件并绑定变更回调。

        Args:
            param: 参数定义（含 widget_type、name、default 等元数据）。
            on_change: 变更回调，签名为 (key, raw_value, param_type)。

        Returns:
            创建的 Qt 控件实例。

        Raises:
            ValueError: 不支持的 widget_type。
        """
        wt = WidgetType.from_string(param.widget_type)
        creator = self._creators.get(wt)
        if creator is None:
            raise ValueError(f"不支持的控件类型: {param.widget_type!r}")
        return creator(param, on_change)

    # ── 控件尺寸 ──

    @staticmethod
    def _apply_size(widget: QWidget, param: ParamDef) -> None:
        """根据 ParamDef 和控件类型设置默认尺寸。

        ``param.width`` / ``param.height`` 显式设置时优先使用，
        否则按控件类型使用内置默认值。
        """
        # ── 宽度 ──
        if param.width is not None:
            widget.setMinimumWidth(param.width)
        elif param.widget_type in ("ToggleSwitch", "QCheckBox"):
            widget.setFixedWidth(44)
        elif param.widget_type == "SliderInput":
            widget.setMinimumWidth(300)
        elif param.widget_type in ("QSpinBox", "QDoubleSpinBox"):
            widget.setMinimumWidth(120)
        elif param.widget_type == "QComboBox":
            widget.setMinimumWidth(200 if param.browsable else 120)
        else:  # QLineEdit / FileBrowser
            widget.setMinimumWidth(200)

        # ── 高度 ──
        if param.height is not None:
            widget.setFixedHeight(param.height)
        elif param.widget_type in ("ToggleSwitch", "QCheckBox"):
            widget.setFixedHeight(22)

    @staticmethod
    def _apply_tooltip(widget: QWidget, param: ParamDef) -> None:
        """把描述与取值范围合成悬浮提示，替代界面上的类型标注。

        提示内容按「描述 → 取值范围 → 默认值」顺序拼装，缺项自动省略。
        """
        lines: list[str] = []
        if param.description:
            lines.append(param.description)

        bounds: list[str] = []
        if param.min is not None or param.max is not None:
            lo = "−∞" if param.min is None else f"{param.min:g}"
            hi = "+∞" if param.max is None else f"{param.max:g}"
            bounds.append(f"范围 {lo} ~ {hi}")
        if param.step is not None:
            bounds.append(f"步长 {param.step:g}")
        if param.unit:
            bounds.append(f"单位 {param.unit}")
        if bounds:
            lines.append("，".join(bounds))

        if param.default is not None and param.default != "":
            lines.append(f"默认值 {param.default}")

        if lines:
            widget.setToolTip("\n".join(lines))

    # ── 内置 creator ──

    def _create_toggle_switch(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> ToggleSwitch:
        """创建自定义开关控件（替代 QCheckBox）。"""
        widget = ToggleSwitch()
        widget.setChecked(bool(param.default))
        self._apply_tooltip(widget, param)
        widget.toggled.connect(
            lambda checked, k=param.key: on_change(k, bool(checked), param.param_type)
        )
        self._apply_size(widget, param)
        return widget

    def _create_checkbox(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> QCheckBox:
        """保留旧 checkbox creator（测试/兼容用）。"""
        widget = QCheckBox()
        widget.setChecked(bool(param.default))
        self._apply_tooltip(widget, param)
        widget.stateChanged.connect(
            lambda state, k=param.key: on_change(k, bool(state), param.param_type)
        )
        self._apply_size(widget, param)
        return widget

    def _create_slider(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> SliderInput:
        """创建滑块 + 数字框联动控件。"""
        minimum = 0.0 if param.min is None else float(param.min)
        maximum = 1.0 if param.max is None else float(param.max)
        decimals = 3 if param.decimal is None else int(param.decimal)
        step = 0.01 if param.step is None else float(param.step)
        default = minimum if param.default is None else float(param.default)
        widget = SliderInput(
            minimum=minimum,
            maximum=maximum,
            decimals=decimals,
            step=step,
            value=default,
        )
        if param.unit:
            widget.spinbox.setSuffix(f" {param.unit}")
        self._apply_tooltip(widget, param)
        widget.valueChanged.connect(
            lambda val, k=param.key: on_change(k, val, param.param_type)
        )
        self._apply_size(widget, param)
        return widget

    def _create_combobox(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> QComboBox:
        widget = QComboBox()
        widget.setEditable(param.edit)
        self._apply_tooltip(widget, param)
        options = param.items or []
        widget.addItems([str(o) for o in options])
        if param.default is not None and param.default != "":
            widget.setCurrentText(str(param.default))
        widget.currentTextChanged.connect(
            lambda text, k=param.key: on_change(k, text, param.param_type)
        )
        self._apply_size(widget, param)
        return widget

    def _create_spinbox(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> QSpinBox:
        widget = QSpinBox()
        if param.min is not None:
            widget.setMinimum(int(param.min))
        if param.max is not None:
            widget.setMaximum(int(param.max))
        if param.step is not None:
            widget.setSingleStep(int(param.step))
        if param.unit:
            widget.setSuffix(f" {param.unit}")
        self._apply_tooltip(widget, param)
        if param.default is not None:
            widget.setValue(int(param.default))
        widget.valueChanged.connect(
            lambda val, k=param.key: on_change(k, val, param.param_type)
        )
        self._apply_size(widget, param)
        return widget

    def _create_double_spinbox(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        if param.min is not None:
            widget.setMinimum(param.min)
        if param.max is not None:
            widget.setMaximum(param.max)
        if param.decimal is not None:
            widget.setDecimals(param.decimal)
        if param.step is not None:
            widget.setSingleStep(param.step)
        if param.unit:
            widget.setSuffix(f" {param.unit}")
        self._apply_tooltip(widget, param)
        if param.default is not None:
            widget.setValue(float(param.default))
        widget.valueChanged.connect(
            lambda val, k=param.key: on_change(k, val, param.param_type)
        )
        self._apply_size(widget, param)
        return widget

    def _create_line_edit(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> QLineEdit:
        widget = QLineEdit(str(param.default) if param.default is not None else "")
        self._apply_tooltip(widget, param)
        widget.editingFinished.connect(
            lambda k=param.key, w=widget, t=param.param_type: on_change(k, w.text(), t)
        )
        self._apply_size(widget, param)
        return widget

    def _create_file_browser(
        self, param: ParamDef, on_change: Callable[[str, Any, str], None],
    ) -> QWidget:
        """创建 QLineEdit + QPushButton 组合的文件浏览控件。"""
        from PySide6.QtWidgets import QHBoxLayout, QPushButton

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        line_edit = QLineEdit(str(param.default) if param.default is not None else "")
        self._apply_tooltip(line_edit, param)
        line_edit.editingFinished.connect(
            lambda k=param.key, w=line_edit, t=param.param_type: on_change(k, w.text(), t)
        )

        browse_btn = QPushButton("…")
        browse_btn.setObjectName(f"Browse_{param.key}_pb")
        # 固定宽高：垂直方向若用 Expanding，描述换行时按钮会被拉高
        browse_btn.setFixedSize(28, 26)
        browse_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        browse_btn.setToolTip(QCoreApplication.translate("Param", "浏览本地文件"))
        browse_btn.clicked.connect(
            lambda k=param.key, w=line_edit, t=param.param_type: self._on_browse(k, w, t, on_change)
        )

        layout.addWidget(line_edit)
        layout.addWidget(browse_btn)
        self._apply_size(container, param)
        return container

    @staticmethod
    def _on_browse(
        key: str,
        line_edit: QLineEdit,
        param_type: str,
        on_change: Callable,
    ) -> None:
        """文件浏览按钮回调 —— 弹出文件对话框。"""
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(line_edit, f"选择 {key}")
        if path:
            line_edit.setText(path)
            on_change(key, path, param_type)
