"""训练/验证/预测/导出的参数配置对话框（View 层）。

由 ``ParamSchemaViewModel`` 驱动，通过 ``ParamWidgetFactory`` 创建控件。
遵循 MVVM 原则：View 仅负责控件读写和信号桥接，业务逻辑在 ViewModel。

参数按 section 用 CollapsibleBox 分组显示。每行参数包含：
标签 + 控件 + 类型标注 + 默认值提示 + 描述。

使用示例::

    vm = ParamSchemaViewModel(schema, param_group="train", task="detect")
    dialog = ParamSchemaDialog(vm, parent=self)
    if dialog.exec():
        apply(vm.get_values())
"""

from __future__ import annotations

import dataclasses
from typing import Any

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListWidgetItem, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QVBoxLayout, QWidget,
)

from openly.modules.training.contracts.param_schema import ParamDef
from openly.modules.training.views.ParamSchemaQT_ui import Ui_Dialog
from openly.modules.training.views.param_widget_factory import ParamWidgetFactory
from openly.modules.training.viewmodels.param_schema_vm import ParamSchemaViewModel
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog
from openly.ui.widgets.collapsible_box import CollapsibleBox, WheelEventFilter


class ParamSchemaDialog(FramelessDialog):
    """训练/验证/预测/导出参数配置对话框（View 层，纯 UI 宿主）。

    以 ``ParamSchemaViewModel`` 为数据源，用 ``ParamWidgetFactory`` 动态生成控件。
    支持：
    - 按经验等级筛选可见参数
    - 按 operations 过滤 + section 分组显示（CollapsibleBox）
    - 控件值变更时通过 ViewModel 触发级联联动
    - 多种控件类型：QLineEdit / QCheckBox / QComboBox / QSpinBox / QDoubleSpinBox
    - 滚轮防护、等级切换确认、文件浏览类型过滤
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
        self._save_on_cancel: bool = False
        self._param_widgets: dict[str, QWidget] = {}
        self._factory: ParamWidgetFactory = ParamWidgetFactory()
        self._wheel_filter: WheelEventFilter = WheelEventFilter()
        self._scroll_area: QScrollArea | None = None
        self._section_boxes: dict[str, CollapsibleBox] = {}

        # ═══════════════════════════════════════════
        # UI 加载
        # ═══════════════════════════════════════════
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        # ── 禁用按钮自动默认行为，防止回车键误触 ──
        self.ui.Ok_pb.setAutoDefault(False)
        self.ui.Ok_pb.setDefault(False)
        self.ui.Reset_pb.setAutoDefault(False)
        self.ui.Cancel_pb.setAutoDefault(False)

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

    @property
    def save_on_cancel(self) -> bool:
        """取消时用户是否选择了保存参数。"""
        return self._save_on_cancel

    # ═══════════════════════════════════════════════════════
    # UI 初始化
    # ═══════════════════════════════════════════════════════

    def _setup_ui(self) -> None:
        """根据当前等级和 schema 重建参数控件列表。

        使用 QScrollArea + CollapsibleBox 分组结构，
        每个 category 一个可折叠分组。
        """
        vm = self._vm
        self.ui.Dialog_title_l.setText(f"{vm.task}: 参数配置 {vm.param_group}")

        layout = self.ui.Args_f.layout()
        if layout is None:
            return

        # ── 清空旧控件（含 scroll_area）──
        self._param_widgets.clear()
        self._section_boxes.clear()
        if self._scroll_area is not None:
            self._scroll_area.deleteLater()
            self._scroll_area = None
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # ── 创建 QScrollArea ──
        scroll_area = QScrollArea(self.ui.Args_f)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setObjectName("args_scroll_area")

        container = QWidget()
        container.setObjectName("ParamsContainer")
        container_layout = QVBoxLayout(container)
        container_layout.setSpacing(10)
        container_layout.setContentsMargins(5, 5, 5, 5)

        # ── 按 section 分组创建 CollapsibleBox ──
        sections = vm.get_sections()
        for section_name, params in sections.items():
            box = self._create_collapsible_box(section_name, params)
            if box:
                self._section_boxes[section_name] = box
                container_layout.addWidget(box)

        container_layout.addStretch(1)
        scroll_area.setWidget(container)

        layout.addWidget(scroll_area)
        self._scroll_area = scroll_area

        # ── 填充左侧导航列表（按 section 排序）──
        nav = self.ui.Nav_lw
        nav.clear()
        for section_name in self._section_boxes:
            item = QListWidgetItem(section_name)
            item.setData(Qt.ItemDataRole.UserRole, {"type": "section", "key": section_name})
            nav.addItem(item)

    def _create_collapsible_box(
        self, title: str, params: list[ParamDef],
        collapsed: bool = False,
    ) -> CollapsibleBox | None:
        """创建可折叠的参数分组，内含参数行 QFrame。

        Args:
            title: 分组标题（如 "基础参数"、"超参数"）。
            params: 该分组的参数定义列表。
            collapsed: 是否默认折叠。

        Returns:
            创建的 CollapsibleBox，若无参数则返回 None。
        """
        if not params:
            return None

        box = CollapsibleBox(title=title, collapsed=collapsed)
        layout = box.content_layout()

        for param_def in params:
            frame = self._create_param_frame(param_def)
            if frame:
                layout.addWidget(frame)

        return box

    def _create_param_frame(self, param_def: ParamDef) -> QFrame | None:
        """创建单个参数的 QFrame 包装行。

        行结构：Label | Widget | (type) | i.e. default
        下方可选描述文本。

        Args:
            param_def: 参数定义。

        Returns:
            创建的 QFrame，创建失败返回 None。
        """
        display_value = self._to_display_value(
            self._vm.get_value(param_def.key), param_def
        )

        # ── 外层 QFrame ──
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setFrameShadow(QFrame.Shadow.Raised)

        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(5, 5, 5, 5)
        frame_layout.setSpacing(2)

        # ── 水平行：标签 + 控件 + 类型 + 默认值 ──
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)

        # 标签（tooltip 显示参数键名）
        label = QLabel(param_def.name)
        label.setToolTip(param_def.key)
        label.setMinimumWidth(160)
        row.addWidget(label)

        # 控件（注入当前值）
        param_with_value = dataclasses.replace(param_def, default=display_value)
        widget = self._factory.create(param_with_value, self._on_widget_value_changed)
        row.addWidget(widget)

        # 安装滚轮过滤器（spinbox / combobox）
        if isinstance(widget, (QSpinBox, QDoubleSpinBox, QComboBox)):
            widget.installEventFilter(self._wheel_filter)

        # 浏览按钮（browsable 参数）
        if param_def.browsable:
            browse_btn = QPushButton("…")
            browse_btn.setObjectName(f"Browse_{param_def.key}_pb")
            browse_btn.setFixedWidth(32)
            browse_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            browse_btn.clicked.connect(
                lambda checked=None, k=param_def.key, w=widget:
                self._on_browse(k, w)
            )
            row.addWidget(browse_btn)

        # 类型标签
        type_label = QLabel(f"({param_def.param_type})")
        type_label.setObjectName(f"type_{param_def.key}")
        type_label.setMinimumWidth(80)
        row.addWidget(type_label)

        # 默认值提示
        default_val = param_def.default
        if default_val is not None and default_val != "":
            default_str = str(default_val)
            if isinstance(default_val, bool):
                default_str = str(default_val)
            default_label = QLabel(f"i.e. {default_str}")
            default_label.setObjectName(f"i_e_{param_def.key}")
            row.addWidget(default_label)

        row.addStretch(1)
        frame_layout.addLayout(row)

        # ── 描述 ──
        if param_def.description:
            desc_label = QLabel(param_def.description)
            desc_label.setObjectName(f"desc_{param_def.key}")
            desc_label.setWordWrap(True)
            frame_layout.addWidget(desc_label)

        self._param_widgets[param_def.key] = widget
        return frame

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接对话框按钮、下拉框和 ViewModel 信号。"""
        # ── 按钮 ──
        self.ui.Ok_pb.clicked.connect(self._on_ok)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Reset_pb.clicked.connect(self._on_reset)
        self.ui.Level_cbb.currentTextChanged.connect(self._on_level_changed)

        # ── 左侧导航（itemClicked 重复点击同一项也会触发）──
        self.ui.Nav_lw.itemClicked.connect(self._on_nav_select)

        # ── ViewModel 信号 → View 更新 ──
        vm = self._vm
        vm.params_rebuild.connect(self._setup_ui)
        vm.widget_refresh_items.connect(self._on_refresh_items)
        vm.widget_set_editable.connect(self._on_set_editable)
        vm.widget_set_value.connect(self._on_set_value)
        vm.warning_requested.connect(self._on_warning_requested)

    # ═══════════════════════════════════════════════════════
    # 控件值更新（View → VM 信号接线）
    # ═══════════════════════════════════════════════════════

    def _on_widget_value_changed(self, key: str, raw_value: Any, param_type: str) -> None:
        """控件值变更 → 委托给 ViewModel 处理。"""
        self._vm.on_widget_value_changed(key, raw_value, param_type)

    def _on_warning_requested(self, message: str) -> None:
        """ViewModel 警告信号 → 弹窗提示用户。"""
        MessageDialog.warning(self, "参数提醒", message)

    # ═══════════════════════════════════════════════════════
    # VM 信号 → 控件更新
    # ═══════════════════════════════════════════════════════

    def _on_refresh_items(self, key: str) -> None:
        """ComboBox 选项列表刷新（级联联动）。

        刷新后若旧值不在新选项中，QComboBox 会自动选中第一项，
        此时需同步通知 ViewModel 更新后台数据，避免 UI 与 _values 不一致。
        """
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
        else:
            # 旧值已失效，QComboBox 自动选中第一项，需同步后台数据
            if options:
                widget.setCurrentIndex(0)
            widget.blockSignals(False)
            self._on_widget_value_changed(
                key, options[0] if options else "", param_def.param_type,
            )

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
        else:  # QLineEdit / FileBrowser
            if raw is None:
                return ""
            if isinstance(raw, list):
                return ",".join(str(x) for x in raw)
            return str(raw)

    # ═══════════════════════════════════════════════════════
    # 文件浏览
    # ═══════════════════════════════════════════════════════

    def _on_browse(self, param_key: str, widget: QWidget) -> None:
        """浏览文件按钮回调 —— 弹出文件选择对话框。

        文件过滤器从 ``ParamDef.file_filter`` 读取，不再使用硬编码映射。
        """
        param_def = self._vm.get_param(param_key)
        file_filter = param_def.file_filter if param_def else ""
        if not file_filter:
            file_filter = "所有文件 (*)"
        title = f"选择 {param_def.name}" if param_def else "选择文件"

        file_path, _ = QFileDialog.getOpenFileName(
            self, title, "", file_filter,
        )

        if not file_path:
            return

        # 更新控件文本
        if isinstance(widget, QLineEdit):
            widget.setText(file_path)
        elif isinstance(widget, QComboBox) and widget.isEditable():
            widget.setEditText(file_path)

        # 通知 ViewModel 值已变更
        param_def = self._vm.get_param(param_key)
        param_type = param_def.param_type if param_def else "string"
        self._on_widget_value_changed(param_key, file_path, param_type)

    # ═══════════════════════════════════════════════════════
    # 信号槽
    # ═══════════════════════════════════════════════════════

    def _on_ok(self) -> None:
        """确认按钮：先做提交前校验。

        - error：弹窗提示后默认不继续（停留在参数对话框）
        - warning：询问是否继续，仅选择「是」才提交
        """
        result = self._vm.validate()
        if result.errors:
            MessageDialog.critical(self, "参数错误", "\n".join(result.errors))
            return
        if result.warnings:
            choice = MessageDialog.question(
                self,
                "参数提醒",
                "\n".join(result.warnings) + "\n\n是否继续？",
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if choice != QDialogButtonBox.StandardButton.Yes:
                return
        self.accept()
        self.done(1)

    def _on_cancel(self) -> None:
        """取消按钮：询问用户是否保存修改后再关闭。

        选择「是」：标记 save_on_cancel，调用方保存参数但不执行操作。
        选择「否」：不保存直接关闭。
        """
        result = MessageDialog.question(
            self, "提示", "是否保存当前已编辑参数",
            buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
        )
        if result is None:  # 用户关闭弹窗，不退出对话框
            return
        if result == QDialogButtonBox.StandardButton.Yes:
            self._save_on_cancel = True
        self.done(0)

    def _on_reset(self) -> None:
        """重置按钮：将所有参数恢复默认值并重建 UI。"""
        self._vm.reset_all()

    def _on_level_changed(self, level: str) -> None:
        """经验等级下拉框切换 → 确认后委托给 ViewModel。

        与旧版 argsconfigM 一致：切换前询问是否保存当前编辑的参数。
        取消/关闭弹窗时恢复原等级。
        """
        if not level or level == self._vm.level:
            return

        # ── 弹窗确认是否保存 ──
        result = MessageDialog.question(
            self, "提示", "是否保存当前已编辑参数",
        )
        if result is None:  # 用户关闭弹窗（点击X按钮）
            self.ui.Level_cbb.blockSignals(True)
            self.ui.Level_cbb.setCurrentText(self._vm.level)
            self.ui.Level_cbb.blockSignals(False)
            return

        if result == QDialogButtonBox.StandardButton.Yes:
            # 保存由 Schema._values 维护，无需额外操作
            pass

        self._vm.set_level(level)

    def _on_nav_select(self, item: QListWidgetItem) -> None:
        """导航列表点击 → 展开折叠分组并滚动到顶部。

        重复点击同一项也会再次跳转。若目标 CollapsibleBox
        处于折叠状态，先展开再滚动。
        """
        if self._scroll_area is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if data is None:
            return

        if data["type"] == "section":
            target = self._section_boxes.get(data["key"])
            # 若 CollapsibleBox 处于折叠状态则先展开
            if isinstance(target, CollapsibleBox) and target.collapsed:
                target.collapsed = False
        else:
            return

        if target is not None:
            self._scroll_to_top(target)

    def _scroll_to_top(self, target: QWidget) -> None:
        """将目标 widget 滚动到 QScrollArea 可视区域顶部。

        使用坐标映射 + 直接设置滚动条值，确保目标始终对齐到顶部，
        避免 ``ensureWidgetVisible`` 在目标较大时居中显示的问题。
        """
        content = self._scroll_area.widget()
        if content is None:
            return
        pos = target.mapTo(content, QPoint(0, 0))
        self._scroll_area.verticalScrollBar().setValue(pos.y())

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
