"""训练/验证/预测/导出的参数配置对话框（View 层）。

由 ``ParamSchemaViewModel`` 驱动，通过 ``ParamWidgetFactory`` 创建控件。
遵循 MVVM 原则：View 仅负责控件读写和信号桥接，业务逻辑在 ViewModel。

使用示例::

    vm = ParamSchemaViewModel(schema, param_group="train", task="detect")
    dialog = ParamSchemaDialog(vm, parent=self)
    if dialog.exec():
        apply(vm.get_values())
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
    QLabel, QLineEdit, QSpinBox, QWidget,
)

from openly.modules.training.contracts.param_schema import ParamDef
from openly.modules.training.views.ParamSchemaQT_ui import Ui_Dialog
from openly.modules.training.views.param_widget_factory import ParamWidgetFactory
from openly.modules.training.viewmodels.param_schema_vm import ParamSchemaViewModel
from openly.ui.framework.base_dialog import FramelessDialog


class ParamSchemaDialog(FramelessDialog):
    """训练/验证/预测/导出参数配置对话框（View 层，纯 UI 宿主）。

    以 ``ParamSchemaViewModel`` 为数据源，用 ``ParamWidgetFactory`` 动态生成控件。
    支持：
    - 按经验等级筛选可见参数
    - 控件值变更时通过 ViewModel 触发级联联动
    - 多种控件类型：QLineEdit / QCheckBox / QComboBox / QSpinBox / QDoubleSpinBox
    """

    def __init__(
        self,
        vm: ParamSchemaViewModel,
        parent=None,
    ) -> None:
        """初始化对话框。

        Args:
            vm: 参数配置 ViewModel（已包含 schema、param_group、task、level）。
            parent: 父窗口。
        """
        super().__init__(parent)
        self._vm: ParamSchemaViewModel = vm
        self._ok: bool = False
        self._param_widgets: dict[str, QWidget] = {}
        self._factory: ParamWidgetFactory = ParamWidgetFactory()

        # ═══════════════════════════════════════════
        # UI 加载
        # ═══════════════════════════════════════════
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        # ── 初始化等级下拉框 ──
        self.ui.Level_cbb.clear()
        self.ui.Level_cbb.addItems(self._vm.available_levels)
        if self._vm.level in self._vm.available_levels:
            self.ui.Level_cbb.setCurrentText(self._vm.level)
        else:
            self.ui.Level_cbb.setCurrentIndex(0)

        self._setup_ui()
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def level(self) -> str:
        """当前经验等级下拉框的选中值。"""
        return self._vm.level

    # ═══════════════════════════════════════════════════════
    # UI 初始化
    # ═══════════════════════════════════════════════════════

    def _setup_ui(self) -> None:
        """根据当前等级和 schema 重建参数控件列表。"""
        vm = self._vm
        self.ui.Dialog_title_l.setText(f"{vm.task}: 参数配置 {vm.param_group}")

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

        # ── 按可见参数列表顺序创建参数行 ──
        for param_def in vm.visible_params():
            self._create_param_row(layout, param_def)

    def _connect(self) -> None:
        """连接对话框按钮、下拉框和 ViewModel 信号。"""
        # ── 按钮 ──
        self.ui.Ok_pb.clicked.connect(self._on_ok)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Reset_pb.clicked.connect(self._on_reset)
        self.ui.Level_cbb.currentTextChanged.connect(self._on_level_changed)

        # ── ViewModel 信号 → View 更新 ──
        vm = self._vm
        vm.params_rebuild.connect(self._setup_ui)
        vm.widget_refresh_items.connect(self._on_refresh_items)
        vm.widget_set_editable.connect(self._on_set_editable)
        vm.widget_set_value.connect(self._on_set_value)

    # ═══════════════════════════════════════════════════════
    # 控件创建
    # ═══════════════════════════════════════════════════════

    def _create_param_row(self, layout, param_def: ParamDef) -> None:
        """创建参数标签 + 控件的水平行，添加到布局中。"""
        display_value = self._to_display_value(
            self._vm.get_value(param_def.key), param_def
        )

        row = QHBoxLayout()
        row.addWidget(QLabel(param_def.name))

        # 注入当前 display_value（工厂读取 param.default，需重写为当前值）
        # 通过临时替换 param 的 default 来传递当前值
        import dataclasses
        param_with_value = dataclasses.replace(param_def, default=display_value)

        widget = self._factory.create(param_with_value, self._on_widget_value_changed)
        row.addWidget(widget)
        layout.addLayout(row)
        self._param_widgets[param_def.key] = widget

    def _clear_layout(self, layout) -> None:
        """递归清空布局中的所有子项。"""
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
            elif item.layout():
                self._clear_layout(item.layout())

    # ═══════════════════════════════════════════════════════
    # 控件值更新（View → VM 信号接线）
    # ═══════════════════════════════════════════════════════

    def _on_widget_value_changed(self, key: str, raw_value: Any, param_type: str) -> None:
        """控件值变更 → 委托给 ViewModel 处理。"""
        self._vm.on_widget_value_changed(key, raw_value, param_type)

    # ═══════════════════════════════════════════════════════
    # VM 信号 → 控件更新
    # ═══════════════════════════════════════════════════════

    def _on_refresh_items(self, key: str) -> None:
        """ComboBox 选项列表刷新（级联联动）。"""
        widget = self._param_widgets.get(key)
        if widget is None or not isinstance(widget, QComboBox):
            return
        param_def = self._vm.get_param(key)
        if param_def is None:
            return
        widget.blockSignals(True)
        current = widget.currentText()
        widget.clear()
        options = param_def.items or []
        widget.addItems([str(o) for o in options])
        if current in options:
            widget.setCurrentText(current)
        widget.blockSignals(False)

    def _on_set_editable(self, key: str, editable: bool) -> None:
        """控件启用/禁用。"""
        widget = self._param_widgets.get(key)
        if widget is not None:
            widget.setEnabled(editable)

    def _on_set_value(self, key: str, value: Any) -> None:
        """程序化赋值控件（级联联动触发的自动赋值）。"""
        widget = self._param_widgets.get(key)
        if widget is None:
            return
        param_def = self._vm.get_param(key)
        if param_def is None:
            return

        display = self._to_display_value(value, param_def)
        widget.blockSignals(True)
        if isinstance(widget, QCheckBox):
            widget.setChecked(display)
        elif isinstance(widget, QComboBox):
            widget.setCurrentText(str(display))
        elif isinstance(widget, QSpinBox):
            widget.setValue(int(display))
        elif isinstance(widget, QDoubleSpinBox):
            widget.setValue(float(display))
        elif isinstance(widget, QLineEdit):
            widget.setText(str(display))
        widget.blockSignals(False)

    # ═══════════════════════════════════════════════════════
    # 值 → 显示格式
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _to_display_value(raw: Any, param_def: ParamDef | None) -> Any:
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
        self._vm.reset_all()

    def _on_level_changed(self, level: str) -> None:
        """经验等级下拉框切换 → 委托给 ViewModel。"""
        if level:
            self._vm.set_level(level)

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
