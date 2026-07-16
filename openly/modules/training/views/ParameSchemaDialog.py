"""训练/验证/预测/导出的参数配置对话框。

整合了原 ``ArgsConfigViewModel`` 和 ``ArgsConfigView``，自包含业务逻辑与 UI。
通过 ``ParamSchema`` 驱动控件生成，支持类型解析、级联联动与等级切换。
"""

from __future__ import annotations

import re
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
    QLabel, QLineEdit, QSpinBox,
)

from openly.modules.training.contracts.param_schema import (
    ParamDef, ParamSchema, ParamUpdates,
)
from openly.modules.training.views.ParamSchemaQT_ui import Ui_Dialog
from openly.ui.framework.base_dialog import FramelessDialog


class ParamSchemaDialog(FramelessDialog):
    """训练/验证/预测/导出参数配置对话框。

    以 ``ParamSchema`` 为数据源，动态生成参数控件的模态对话框。
    支持：
    - 按经验等级（初级/中级/高级）筛选可见参数
    - 控件值变更时触发级联联动（刷新选项、设置可编辑状态、程序化赋值）
    - 多种控件类型：QLineEdit / QCheckBox / QComboBox / QSpinBox / QDoubleSpinBox
    - 联合类型解析（如 ``"bool|string"``、``"int|list[int]"``）

    使用示例::

        dialog = ArgsConfigDialog(param_schema, param_group="train", task="detect", parent=self)
        ok, values = dialog.exec()
        if ok:
            apply(values)
    """

    def __init__(
        self,
        param_schema: ParamSchema,
        param_group: str = "train",
        task: str = "detect",
        level: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)

        # ═══════════════════════════════════════════
        # 内部状态
        # ═══════════════════════════════════════════
        self._param_schema: ParamSchema = param_schema
        self._param_group: str = param_group
        self._task: str = task
        self._ok: bool = False
        self._param_widgets: dict[str, QLineEdit | QCheckBox | QComboBox | QSpinBox | QDoubleSpinBox] = {}

        # ═══════════════════════════════════════════
        # UI 加载
        # ═══════════════════════════════════════════
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        # ── 初始化等级下拉框 ──
        self.ui.Level_cbb.clear()
        self.ui.Level_cbb.addItems(list(self._param_schema.level_params.keys()))
        if level and level in self._param_schema.level_params:
            self.ui.Level_cbb.setCurrentText(level)
        else:
            self.ui.Level_cbb.setCurrentIndex(0)

        self._setup_ui()
        self._connect_signals()

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def level(self) -> str:
        """当前经验等级下拉框的选中值。"""
        return self.ui.Level_cbb.currentText()

    # ═══════════════════════════════════════════════════════
    # UI 初始化
    # ═══════════════════════════════════════════════════════

    def _setup_ui(self) -> None:
        """根据当前等级和 schema 重建参数控件列表。

        每次等级切换或重置时调用，清空旧控件并重新创建。
        """
        self.ui.Dialog_title_l.setText(f"{self._task}: 参数配置 {self._param_group}")

        level = self.ui.Level_cbb.currentText()
        visible_params = self._param_schema.level_params.get(level, [])

        layout = self.ui.Args_f.layout()
        if layout is None:
            return

        # ── 清空旧控件 ──
        self._param_widgets.clear()
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

        # ── 按 schema 顺序创建参数行 ──
        for param_key in visible_params:
            param_def = self.get_param_definition(param_key)
            if param_def is None:
                continue
            self._create_param_widget(layout, param_key, param_def)

    def _connect_signals(self) -> None:
        """连接对话框按钮和下拉框信号。"""
        self.ui.Ok_pb.clicked.connect(self._on_ok)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Reset_pb.clicked.connect(self._on_reset)
        self.ui.Level_cbb.currentTextChanged.connect(self._on_level_changed)

    # ═══════════════════════════════════════════════════════
    # 控件创建与管理
    # ═══════════════════════════════════════════════════════

    def _create_param_widget(self, layout, key: str, param_def: ParamDef) -> None:
        """根据 ``ParamDef.widget_type`` 创建对应的输入控件行。

        支持的控件类型：
        - QCheckBox（布尔开关）
        - QComboBox（下拉选择，支持可编辑模式）
        - QSpinBox（整数微调）
        - QDoubleSpinBox（浮点微调）
        - QLineEdit（文本输入，默认回退）

        每行由 QLabel + 控件组成，添加到 ``layout`` 中。
        """
        widget_type = param_def.widget_type
        param_type = param_def.param_type
        default = self.get_value(key)
        label_text = param_def.name

        row = QHBoxLayout()
        row.addWidget(QLabel(label_text))

        if widget_type == "QCheckBox":
            widget = QCheckBox()
            widget.setChecked(default)
            widget.stateChanged.connect(
                lambda state, k=key: self._on_value_changed(k, bool(state), param_type)
            )
        elif widget_type == "QComboBox":
            widget = QComboBox()
            widget.setEditable(param_def.edit)
            options = param_def.items or []
            widget.addItems([str(o) for o in options])
            widget.setCurrentText(default)
            widget.currentTextChanged.connect(
                lambda text, k=key: self._on_value_changed(k, text, param_type)
            )
        elif widget_type == "QSpinBox":
            widget = QSpinBox()
            if param_def.min is not None:
                widget.setMinimum(int(param_def.min))
            if param_def.max is not None:
                widget.setMaximum(int(param_def.max))
            if param_def.step is not None:
                widget.setSingleStep(int(param_def.step))
            widget.setValue(default)
            widget.valueChanged.connect(
                lambda val, k=key: self._on_value_changed(k, val, param_type)
            )
        elif widget_type == "QDoubleSpinBox":
            widget = QDoubleSpinBox()
            if param_def.min is not None:
                widget.setMinimum(param_def.min)
            if param_def.max is not None:
                widget.setMaximum(param_def.max)
            if param_def.decimal is not None:
                widget.setDecimals(param_def.decimal)
            if param_def.step is not None:
                widget.setSingleStep(param_def.step)
            widget.setValue(default)
            widget.valueChanged.connect(
                lambda val, k=key: self._on_value_changed(k, val, param_type)
            )
        else:  # QLineEdit（默认）
            widget = QLineEdit(default)
            widget.editingFinished.connect(
                lambda k=key, w=widget, t=param_type: self._on_value_changed(k, w.text(), t)
            )

        row.addWidget(widget)
        layout.addLayout(row)
        self._param_widgets[key] = widget

    def _clear_layout(self, layout) -> None:
        """递归清空布局中的所有子项。"""
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    def _update_widget_value(self, key: str, value: Any) -> None:
        """程序化更新控件值和 ``ParamDef.current_value``（不触发信号）。

        用于 ``_apply_param_updates`` 中的级联赋值场景，
        通过 ``blockSignals`` 避免触发二次变更。
        """
        widget = self._param_widgets.get(key)
        if widget is None:
            return
        param_def = self.get_param_definition(key)
        if param_def is None:
            return

        param_def.current_value = value
        display = self._to_display_value(value, param_def)

        widget.blockSignals(True)
        if isinstance(widget, QCheckBox):
            widget.setChecked(display)
        elif isinstance(widget, QComboBox):
            widget.setCurrentText(display)
        elif isinstance(widget, QSpinBox):
            widget.setValue(display)
        elif isinstance(widget, QDoubleSpinBox):
            widget.setValue(display)
        elif isinstance(widget, QLineEdit):
            widget.setText(display)
        widget.blockSignals(False)

    # ═══════════════════════════════════════════════════════
    # 参数获取
    # ═══════════════════════════════════════════════════════

    def get_param_definition(self, param_key: str) -> ParamDef | None:
        """获取指定参数的完整定义。

        委托给 ``ParamSchema.get()``，自动按当前 group 和 task 查找。
        """
        return self._param_schema.get(param_key, self._param_group, self._task)

    def get_value(self, key: str, default: Any = None) -> Any:
        """获取单个参数的显示值。

        优先级：current_value > param_def.default > default。
        原始值通过 ``_to_display_value`` 转换为控件可直接使用的格式。
        """
        param_def = self.get_param_definition(key)
        raw = default
        if param_def is not None:
            if param_def.current_value is not None:
                raw = param_def.current_value
            elif param_def.default is not None:
                raw = param_def.default
        return self._to_display_value(raw, param_def)

    def _to_display_value(self, raw: Any, param_def: ParamDef | None) -> Any:
        """将原始值转换为控件可显示的格式。

        - QCheckBox → bool
        - QSpinBox → int
        - QDoubleSpinBox → float
        - QComboBox / QLineEdit → str（list 转为逗号分隔字符串）
        """
        if param_def is None:
            return str(raw) if raw is not None else ""

        wt = param_def.widget_type
        if wt == "QCheckBox":
            return bool(raw)
        elif wt == "QSpinBox":
            return int(raw) if raw is not None else 0
        elif wt == "QDoubleSpinBox":
            return float(raw) if raw is not None else 0.0
        elif wt == "QComboBox":
            return str(raw) if raw is not None else ""
        else:  # QLineEdit
            if raw is None:
                return ""
            if isinstance(raw, list):
                return ",".join(str(x) for x in raw)
            return str(raw)

    def reset_values(self) -> None:
        """将所有参数的 current_value 置为 None（回退到 default）。"""
        for param_def in self._param_schema.all_paramDefs().values():
            param_def.current_value = param_def.default

    # ═══════════════════════════════════════════════════════
    # 值解析
    # ═══════════════════════════════════════════════════════

    def _parse_value(self, value: Any, param_type: str) -> Any:
        """将控件值解析为对应的 Python 类型。

        支持联合类型（如 ``"bool|string"``、``"int|list[int]"``），
        按 ``|`` 分隔后依次尝试解析，返回首个成功的解析结果。
        空字符串直接返回 None。
        """
        if value == "":
            return None

        types = [t.strip() for t in param_type.split("|")]
        for t in types:
            try:
                return self._parse_single_type(value, t)
            except (ValueError, TypeError):
                continue

        # 所有类型都解析失败，返回原值
        return value

    def _parse_single_type(self, value: Any, pt: str) -> Any:
        """解析单个类型，解析失败抛出 ValueError。

        支持的类型：
        - ``string`` / ``int`` / ``float`` / ``bool`` / ``optional``
        - ``list[int]``（从逗号分隔字符串解析）
        - ``dict``（仅支持直接传入 dict）
        - 未知类型回退为 ``str()``
        """
        pt = pt.strip()
        if pt == "string":
            return str(value)
        elif pt == "int":
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            return int(float(value))
        elif pt == "float":
            if isinstance(value, float):
                return value
            return float(value)
        elif pt == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lower = value.lower()
                if lower in ("true", "1", "yes"):
                    return True
                if lower in ("false", "0", "no"):
                    return False
            raise ValueError(f"无法解析为 bool: {value!r}")
        elif pt == "optional":
            if value is None or (isinstance(value, str) and value.lower() in ("none", "null")):
                return None
            raise ValueError(f"无法解析为 None: {value!r}")
        elif pt.lower() in ("list", "list[int]") or pt.lower().startswith("list["):
            if isinstance(value, list):
                return value
            if not isinstance(value, str):
                raise ValueError(f"不是字符串，无法按列表解析: {value!r}")
            s = value.strip()
            # 不含逗号或方括号的不视为列表，让联合类型继续尝试
            if "," not in s and "[" not in s:
                raise ValueError(f"不是列表格式: {value!r}")
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            parts = [x.strip() for x in s.split(",") if x.strip()]
            # 提取内层类型（如 "list[int]" → "int"）
            m = re.match(r"list\[(.+)\]", pt, re.IGNORECASE)
            inner_type = m.group(1).strip() if m else "string"
            result = []
            for p in parts:
                try:
                    result.append(self._parse_single_type(p, inner_type))
                except (ValueError, TypeError):
                    result.append(p)
            return result
        elif pt == "dict":
            if isinstance(value, dict):
                return value
            raise ValueError(f"不支持从字符串解析 dict: {value!r}")
        else:
            # 未知类型，视为字符串
            return str(value)

    # ═══════════════════════════════════════════════════════
    # 级联更新
    # ═══════════════════════════════════════════════════════

    def _on_value_changed(self, key: str, value: Any, param_type: str) -> None:
        """控件值变更时同步到 schema 并触发级联联动。

        1. 解析控件值为 Python 类型
        2. 通知 schema（内部设置 current_value），获取 ``ParamUpdates``
        3. 应用级联更新（刷新选项、设置可编辑状态、程序化赋值）
        """
        parsed = self._parse_value(value, param_type)

        updates = self._param_schema.on_value_changed(
            key, parsed, self._param_group, self._task
        )
        if not updates.is_empty():
            self._apply_param_updates(updates)

    def _apply_param_updates(self, updates: ParamUpdates) -> None:
        """应用 ``on_value_changed`` 返回的级联更新到 UI。

        处理三种更新类型：
        - **刷新选项列表**：清空 QComboBox 并重新填充 items
        - **设置可编辑状态**：启用/禁用控件
        - **程序化赋值**：通过 ``_update_widget_value`` 设置值
        """
        # ── 刷新 ComboBox 选项列表 ──
        for refresh_key in updates.refresh_items:
            widget = self._param_widgets.get(refresh_key)
            if widget is None or not isinstance(widget, QComboBox):
                continue
            param_def = self.get_param_definition(refresh_key)
            if param_def is None:
                continue
            widget.blockSignals(True)
            current = widget.currentText()
            widget.clear()
            options = param_def.items or []
            widget.addItems([str(o) for o in options])
            if current in options:
                widget.setCurrentText(current)
            widget.blockSignals(False)

        # ── 设置控件可编辑状态 ──
        for edit_key, editable in updates.set_editable.items():
            widget = self._param_widgets.get(edit_key)
            if widget is not None:
                widget.setEnabled(editable)

        # ── 程序化赋值 ──
        for set_key, set_val in updates.set_value.items():
            self._update_widget_value(set_key, set_val)

    # ═══════════════════════════════════════════════════════
    # 信号槽
    # ═══════════════════════════════════════════════════════

    def _on_ok(self) -> None:
        """确认按钮：标记为已接受并关闭对话框。"""
        self.accept()
        self.done(1)

    def _on_cancel(self) -> None:
        """取消按钮：标记为已取消并关闭对话框。"""
        self.cancel()
        self.done(0)

    def _on_reset(self) -> None:
        """重置按钮：将所有参数恢复默认值并重建 UI。"""
        self.reset_values()
        self._setup_ui()

    def _on_level_changed(self, level: str) -> None:
        """经验等级下拉框切换时重建参数列表。"""
        if level:
            self._setup_ui()

    # ═══════════════════════════════════════════════════════
    # 对话框 API
    # ═══════════════════════════════════════════════════════

    def accept(self) -> None:
        """标记对话框为已接受状态。"""
        self._ok = True

    def cancel(self) -> None:
        """标记对话框为已取消状态。"""
        self._ok = False

    def exec(self) -> bool:
        """显示模态对话框并返回确认状态。

        Returns:
            True 表示用户点击了确定，False 表示取消。
        """
        super().exec()
        return self._ok

    # ═══════════════════════════════════════════════════════
    # 事件处理
    # ═══════════════════════════════════════════════════════

    def keyPressEvent(self, event) -> None:
        """阻止回车键关闭对话框（防止误操作）。"""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            return
        super().keyPressEvent(event)
