"""训练/验证/预测/导出的参数配置对话框（View 层）。

由 ``ParamSchemaViewModel`` 驱动，通过 ``ParamWidgetFactory`` 创建控件。
遵循 MVVM 原则：View 仅负责控件读写和信号桥接，业务逻辑在 ViewModel。

参数按 section 用 CollapsibleBox 分组显示。每行参数结构为：
标签 + 控件 + 类型标注 + 默认值提示；描述另起一行。
行容器使用 ``QFrame#ParamRow_f`` 透明背景，支持 hover / 已修改高亮。

使用示例::

    vm = ParamSchemaViewModel(schema, param_group="train", task="detect")
    dialog = ParamSchemaDialog(vm, parent=self)
    if dialog.exec():
        apply(vm.get_values())
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QAction, QKeyEvent
from PySide6.QtWidgets import (
    QComboBox, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFrame,
    QHBoxLayout, QLabel, QLineEdit, QListWidgetItem, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from openly.modules.training.contracts.param_preset import (
    CATEGORY_AUGMENT,
    CATEGORY_CUSTOM,
    CATEGORY_FUNCTIONAL,
    CATEGORY_HYBRID,
    CATEGORY_SPEED,
    ParamPreset,
    make_custom_preset_spec,
    preset_output_path,
)
from openly.modules.training.contracts import param_i18n_strings as _param_i18n_strings  # noqa: F401
from openly.modules.training.contracts import preset_i18n_strings as _preset_i18n_strings  # noqa: F401
from openly.modules.training.contracts.param_schema import ParamDef
from openly.modules.training.viewmodels.param_schema_vm import ParamSchemaViewModel
from openly.modules.training.views.ParamSchemaQT_ui import Ui_Dialog
from openly.modules.training.views.param_widget_factory import ParamWidgetFactory
from openly.share.i18n import is_english, param_display_name, tr
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import InputDialog, MessageDialog
from openly.ui.widgets.collapsible_box import CollapsibleBox, WheelEventFilter
from openly.ui.widgets.slider_input import SliderInput
from openly.ui.widgets.toggle_switch import ToggleSwitch

# 搜索输入的去抖间隔（毫秒），避免每敲一键就重排 100+ 行
_SEARCH_DEBOUNCE_MS = 180

# 预设文案上下文。用变量传入，避免 lupdate 把字面量 "Preset" 当成待翻译源文。
_PRESET_CTX = "Preset"

# 预设菜单大类：顺序即菜单展示顺序，子菜单内直接列预设、不再分子标题
_PRESET_MENU_SPECS: tuple[tuple[str, str], ...] = (
    (CATEGORY_HYBRID, "综合"),
    (CATEGORY_FUNCTIONAL, "功能"),
    (CATEGORY_SPEED, "收敛速度"),
    (CATEGORY_AUGMENT, "数据增强"),
    (CATEGORY_CUSTOM, "自定义"),
)


class ParamSchemaDialog(FramelessDialog):
    """训练/验证/预测/导出参数配置对话框（View 层，纯 UI 宿主）。

    以 ``ParamSchemaViewModel`` 为数据源，用 ``ParamWidgetFactory`` 动态生成控件。
    支持：

    - 按经验等级筛选可见参数
    - 按 operations 过滤 + section 分组显示（CollapsibleBox）
    - 关键字搜索（名称 / 键名 / 描述），命中的分组自动展开
    - 预设菜单（功能性 / 综合配方 / 收敛速度 / 数据增强）
    - 把当前改动保存到「自定义」预设（只需命名）
    - 控件值变更时通过 ViewModel 触发级联联动
    - 已修改参数的行高亮 + 单行恢复默认
    - 滚轮防护、等级切换保留已改参数与折叠状态、文件浏览类型过滤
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
        self._row_frames: dict[str, QFrame] = {}
        self._reset_buttons: dict[str, QToolButton] = {}
        self._dev_labels: list[QWidget] = []
        self._factory: ParamWidgetFactory = ParamWidgetFactory()
        self._wheel_filter: WheelEventFilter = WheelEventFilter()
        self._scroll_area: QScrollArea | None = None
        self._section_boxes: dict[str, CollapsibleBox] = {}
        self._section_params: dict[str, list[ParamDef]] = {}
        self._search_text: str = ""
        self._preset_actions: list[QAction] = []
        self._category_menus: dict[str, QMenu] = {}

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
        self.ui.PresetMenu_pb.setAutoDefault(False)
        self.ui.AddPreset_pb.setAutoDefault(False)
        self.ui.ToggleAll_pb.setAutoDefault(False)

        # ── 初始化等级下拉框（显示译文，userData 仍为中文落盘值）──
        self._fill_level_combo()

        # ── 初始化预设菜单 ──
        self._setup_presets()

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

        重建前记录折叠状态与滚动位置，重建后恢复，避免切等级 /
        套预设后视图跳回顶部。
        """
        vm = self._vm
        self.ui.Dialog_title_l.setText(
            self.tr("%1 · %2 参数配置")
            .replace("%1", vm.task)
            .replace("%2", vm.param_group)
        )

        layout = self.ui.Args_f.layout()
        if layout is None:
            return

        # ── 保存重建前的视图状态 ──
        collapsed = {name: box.collapsed for name, box in self._section_boxes.items()}
        scroll_pos = (
            self._scroll_area.verticalScrollBar().value()
            if self._scroll_area is not None else 0
        )

        # ── 清空旧控件（含 scroll_area）──
        self._clear_param_widgets()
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
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setObjectName("args_scroll_area")

        container = QWidget()
        container.setObjectName("ParamsContainer")
        container_layout = QVBoxLayout(container)
        container_layout.setSpacing(6)
        container_layout.setContentsMargins(4, 4, 8, 4)

        # ── 按 section 分组创建 CollapsibleBox（键用中文，标题用译文）──
        self._section_params = vm.get_sections()
        name_col_w = self._measure_name_column_width(self._section_params)
        for section_name, params in self._section_params.items():
            box = self._create_collapsible_box(
                section_name, params, name_col_width=name_col_w,
            )
            if box:
                self._section_boxes[section_name] = box
                if section_name in collapsed:
                    box.collapsed = collapsed[section_name]
                container_layout.addWidget(box)

        container_layout.addStretch(1)
        scroll_area.setWidget(container)

        layout.addWidget(scroll_area)
        self._scroll_area = scroll_area

        # ── 填充左侧导航列表（按 section 排序）──
        self._populate_nav()
        self._wire_scroll_sync()

        # ── 恢复滚动位置 ──
        QTimer.singleShot(
            0, lambda: scroll_area.verticalScrollBar().setValue(scroll_pos),
        )

        # ── 应用当前搜索词 / 类型标注开关 ──
        self._apply_search(self._search_text)
        self._apply_dev_visibility(self.ui.Dev_cb.isChecked())
        self._refresh_status()

    def _clear_param_widgets(self) -> None:
        """清空参数控件与索引字典。"""
        self._param_widgets.clear()
        self._row_frames.clear()
        self._reset_buttons.clear()
        self._dev_labels.clear()
        self._section_boxes.clear()

    def _populate_nav(self) -> None:
        """按分组填充左侧导航列表，附带可见参数计数。"""
        nav = self.ui.Nav_lw
        nav.clear()
        for section_name, box in self._section_boxes.items():
            params = self._section_params.get(section_name, [])
            title = tr("Param", section_name)
            item = QListWidgetItem(f"{title}  ({len(params)})")
            item.setData(
                Qt.ItemDataRole.UserRole, {"type": "section", "key": section_name},
            )
            nav.addItem(item)

    def _fill_level_combo(self) -> None:
        """填充经验等级下拉：显示译文，数据仍为中文落盘值。"""
        cbb = self.ui.Level_cbb
        current = self._vm.level
        cbb.blockSignals(True)
        cbb.clear()
        for level in self._vm.available_levels:
            cbb.addItem(tr("Param", level), level)
        idx = cbb.findData(current)
        cbb.setCurrentIndex(idx if idx >= 0 else 0)
        cbb.blockSignals(False)

    def _measure_name_column_width(
        self, sections: dict[str, list[ParamDef]],
    ) -> int:
        """按当前语言测量本页最长参数名，作为名称列最小宽度。"""
        fm = self.fontMetrics()
        widest = 160
        for params in sections.values():
            for param_def in params:
                text = param_display_name(param_def.key, param_def.name)
                widest = max(widest, fm.horizontalAdvance(text) + 16)
        return widest

    def retranslate(self) -> None:
        """语言切换后刷新等级、预设与参数区文案。"""
        if hasattr(self.ui, "retranslateUi"):
            self.ui.retranslateUi(self)
        self._fill_level_combo()
        self._setup_presets()
        self._setup_ui()


    def _wire_scroll_sync(self) -> None:
        """滚动参数区时让左侧导航跟随高亮当前可见分组。"""
        if self._scroll_area is None:
            return
        self._scroll_area.verticalScrollBar().valueChanged.connect(
            self._on_scroll_changed,
        )

    # ═══════════════════════════════════════════════════════
    # 预设菜单
    # ═══════════════════════════════════════════════════════

    def _setup_presets(self) -> None:
        """把预设构建成「套用预设 ▾」下的子菜单。

        子菜单为「综合 / 功能 / 收敛速度 / 数据增强 / 自定义」，
        各自直接列出该类预设，不再按 branch 分子标题。
        空类仍保留子菜单，便于用户感知分类结构。
        """
        btn = self.ui.PresetMenu_pb
        old_menu = btn.menu()
        menu = QMenu(btn)
        self._preset_actions.clear()
        self._category_menus.clear()

        by_category: dict[str, list[ParamPreset]] = {
            category: [] for category, _ in _PRESET_MENU_SPECS
        }
        for preset in self._vm.presets:
            by_category.setdefault(preset.category, []).append(preset)

        for category, title in _PRESET_MENU_SPECS:
            sub = QMenu(tr(_PRESET_CTX, title), menu)
            menu.addMenu(sub)
            self._category_menus[category] = sub
            for preset in by_category.get(category, []):
                action = sub.addAction(tr(_PRESET_CTX, preset.name))
                if preset.description:
                    tip = tr(_PRESET_CTX, preset.description)
                    action.setToolTip(tip)
                    action.setStatusTip(tip)
                action.triggered.connect(
                    lambda checked=False, p=preset: self._on_preset_triggered(p),
                )
                self._preset_actions.append(action)
            if not by_category.get(category):
                empty = sub.addAction(self.tr("（暂无预设）"))
                empty.setEnabled(False)

        btn.setMenu(menu)
        if old_menu is not None:
            old_menu.deleteLater()
        has_presets = bool(self._vm.presets)
        btn.setEnabled(has_presets)
        if not has_presets:
            btn.setToolTip(
                self.tr(
                    "未找到预设：resources/cfg/yolo/{functional,hybrid,speed,augment}/"
                )
            )

    def _on_preset_triggered(self, preset: ParamPreset) -> None:
        """预设菜单项被点击 → 预览变更 → 确认后套用。

        确认框列出将被改写的参数（中文名 + 当前值 → 新值）。
        若当前值已与预设一致，提示后直接返回，不重复套用。
        """
        changes, _skipped = self._vm.preview_preset(preset)
        preset_name = tr(_PRESET_CTX, preset.name)
        if not changes:
            MessageDialog.information(
                self,
                self.tr("套用预设"),
                self.tr("当前参数已与预设「%1」一致，无需套用。").replace(
                    "%1", preset_name
                ),
            )
            return

        lines = [
            self.tr("套用预设「%1」将修改以下 %2 项参数：")
            .replace("%1", preset_name)
            .replace("%2", str(len(changes))),
            "",
        ]
        for change in changes:
            old_s = _format_preset_value(change.old_value)
            new_s = _format_preset_value(change.new_value)
            label = param_display_name(change.key, change.name)
            if is_english():
                lines.append(f"· {label}: {old_s} → {new_s}")
            else:
                lines.append(f"· {label}（{change.key}）：{old_s} → {new_s}")
        lines.append("")
        lines.append(self.tr("是否继续？"))
        if preset.description:
            lines.insert(0, tr(_PRESET_CTX, preset.description))
            lines.insert(1, "")

        choice = MessageDialog.question(
            self, self.tr("套用预设"), "\n".join(lines),
            buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
        )
        if choice != QDialogButtonBox.StandardButton.Yes:
            return

        self._vm.apply_preset(preset)
        self.ui.Status_l.setText(
            self.tr("已套用预设「%1」（改 %2 项），可点「重置」撤销")
            .replace("%1", preset_name)
            .replace("%2", str(len(changes)))
        )

    def _on_add_preset(self) -> None:
        """把当前相对默认值的改动保存到「自定义」预设。

        只询问名称。大类、文件标识和排序由程序生成。
        同名文件已存在时询问是否覆盖。保存成功后刷新预设菜单。
        """
        values = self._vm.collect_preset_values()
        if not values:
            MessageDialog.warning(
                self,
                self.tr("无法添加预设"),
                self.tr(
                    "当前参数均为默认值，没有可写入预设的改动。\n"
                    "图像宽高不会写入预设。"
                ),
            )
            return

        name, accepted = InputDialog.get_text(
            self,
            self.tr("添加到预设"),
            self.tr("将把 %1 项改动保存到「自定义」。请输入预设名称：").replace(
                "%1", str(len(values))
            ),
        )
        if not accepted:
            return
        if not name.strip():
            MessageDialog.warning(
                self, self.tr("无法添加预设"), self.tr("请填写预设名称。"),
            )
            return

        spec = make_custom_preset_spec(name, self._vm.task, self._vm.param_group)
        path = Path(preset_output_path(spec.category, spec.key))
        if path.exists():
            choice = MessageDialog.question(
                self,
                self.tr("覆盖预设"),
                self.tr(
                    "自定义预设「%1」已存在。\n覆盖后原内容会被替换。是否继续？"
                ).replace("%1", spec.name),
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if choice != QDialogButtonBox.StandardButton.Yes:
                return

        saved = self._vm.save_user_preset(spec, values)
        if saved is None:
            return
        self._setup_presets()
        self.ui.Status_l.setText(
            self.tr("已添加预设「%1」（%2 项参数）")
            .replace("%1", spec.name)
            .replace("%2", str(len(values)))
        )

    # ═══════════════════════════════════════════════════════
    # 分组 / 参数行
    # ═══════════════════════════════════════════════════════

    def _create_collapsible_box(
        self,
        title: str,
        params: list[ParamDef],
        collapsed: bool = False,
        name_col_width: int = 160,
    ) -> CollapsibleBox | None:
        """创建可折叠的参数分组，内含参数行。

        Args:
            title: 分组标题键（中文，如 "基础参数"）；显示时翻译。
            params: 该分组的参数定义列表。
            collapsed: 是否默认折叠。
            name_col_width: 参数名列最小宽度（按当前语言最长名测量）。

        Returns:
            创建的 CollapsibleBox，若无参数则返回 None。
        """
        if not params:
            return None

        box = CollapsibleBox(title=tr("Param", title), collapsed=collapsed)
        layout = box.content_layout()

        for param_def in params:
            frame = self._create_param_frame(param_def, name_col_width=name_col_width)
            if frame:
                layout.addWidget(frame)

        return box

    def _create_param_frame(
        self, param_def: ParamDef, name_col_width: int = 160,
    ) -> QFrame | None:
        """创建单个参数的 QFrame 包装行。

        行结构恢复为原先布局::

            第一行：标签 | 控件 | [浏览] | (类型) | i.e. 默认值 | ↺ | stretch
            第二行：描述文本（可选，自动换行）

        仅将外层容器改为 ``QFrame#ParamRow_f`` 透明背景，便于 hover /
        已修改高亮，不改动原有控件排列。

        Args:
            param_def: 参数定义。

        Returns:
            创建的 QFrame，创建失败返回 None。
        """
        key = param_def.key
        display_value = self._to_display_value(self._vm.get_value(key), param_def)

        # ── 外层 QFrame（保留 ParamRow_f 透明背景，便于 QSS 高亮）──
        frame = QFrame()
        frame.setObjectName("ParamRow_f")
        frame.setFrameShape(QFrame.Shape.NoFrame)
        frame.setProperty("modified", False)

        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(5, 5, 5, 5)
        frame_layout.setSpacing(2)

        # ── 水平行：标签 + 控件 + 类型 + 默认值 ──
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)

        # 标签：中文用 name，英文用 key；tooltip 始终为 key
        label = QLabel(param_display_name(param_def.key, param_def.name))
        label.setObjectName(f"name_{key}")
        label.setToolTip(param_def.key)
        label.setMinimumWidth(name_col_width)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        row.addWidget(label)

        # 控件（注入当前值）
        param_with_value = dataclasses.replace(param_def, default=display_value)
        widget = self._factory.create(param_with_value, self._on_widget_value_changed)
        row.addWidget(widget)
        self._install_wheel_filter(widget)

        # 浏览按钮（browsable 参数）
        if param_def.browsable:
            browse_btn = QPushButton("…")
            browse_btn.setObjectName(f"Browse_{key}_pb")
            browse_btn.setFixedWidth(32)
            browse_btn.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed,
            )
            browse_btn.setToolTip(
                self.tr("选择目录")
                if param_def.browse_directory
                else self.tr("浏览本地文件")
            )
            browse_btn.clicked.connect(
                lambda checked=None, k=key, w=widget: self._on_browse(k, w)
            )
            row.addWidget(browse_btn)

        # 类型标签（默认隐藏，由「显示类型」开关控制）
        type_label = QLabel(f"({param_def.param_type})")
        type_label.setObjectName(f"type_{key}")
        type_label.setMinimumWidth(80)
        type_label.setVisible(self.ui.Dev_cb.isChecked())
        row.addWidget(type_label)
        self._dev_labels.append(type_label)

        # 默认值提示
        default_val = param_def.default
        if default_val is not None and default_val != "":
            default_label = QLabel(f"i.e. {default_val}")
            default_label.setObjectName(f"i_e_{key}")
            row.addWidget(default_label)

        # 恢复默认按钮（仅在已修改时显示）
        reset_btn = self._create_reset_button(key)
        row.addWidget(reset_btn)

        row.addStretch(1)
        frame_layout.addLayout(row)

        # ── 描述 ──
        if param_def.description:
            desc_label = QLabel(tr("Param", param_def.description))
            desc_label.setObjectName(f"desc_{key}")
            desc_label.setWordWrap(True)
            frame_layout.addWidget(desc_label)

        self._param_widgets[key] = widget
        self._row_frames[key] = frame
        self._reset_buttons[key] = reset_btn
        self._refresh_row_state(key)
        return frame

    def _create_reset_button(self, key: str) -> QToolButton:
        """创建行内「恢复默认」按钮，默认隐藏。"""
        btn = QToolButton()
        btn.setObjectName(f"Reset_{key}_pb")
        btn.setText("↺")
        btn.setToolTip(self.tr("恢复此参数的默认值"))
        btn.setFixedSize(22, 22)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setVisible(False)
        btn.clicked.connect(lambda checked=None, k=key: self._on_reset_param(k))
        return btn

    def _install_wheel_filter(self, widget: QWidget) -> None:
        """给数值 / 下拉控件安装滚轮过滤器，防止误改值。"""
        if isinstance(widget, (QSpinBox, QDoubleSpinBox, QComboBox)):
            widget.installEventFilter(self._wheel_filter)
        elif isinstance(widget, SliderInput):
            widget.spinbox.installEventFilter(self._wheel_filter)
            widget.slider.installEventFilter(self._wheel_filter)

    # ═══════════════════════════════════════════════════════
    # 行状态（已修改高亮）
    # ═══════════════════════════════════════════════════════

    def _refresh_row_state(self, key: str) -> None:
        """刷新单个参数行的「已修改」视觉状态。"""
        modified = self._vm.is_modified(key)

        frame = self._row_frames.get(key)
        if frame is not None:
            frame.setProperty("modified", modified)
            _repolish(frame)

        btn = self._reset_buttons.get(key)
        if btn is not None:
            btn.setVisible(modified)

    def _refresh_all_row_states(self) -> None:
        """刷新所有参数行的「已修改」状态（值批量变化后调用）。"""
        for key in self._row_frames:
            self._refresh_row_state(key)
        self._refresh_status()

    def _refresh_status(self) -> None:
        """更新底部状态提示：已修改参数数量。"""
        if not self._row_frames:
            self.ui.Status_l.setText("")
            return
        count = len([k for k in self._row_frames if self._vm.is_modified(k)])
        if count:
            self.ui.Status_l.setText(
                self.tr("已修改 %1 项参数").replace("%1", str(count))
            )
        else:
            self.ui.Status_l.setText(self.tr("全部参数为默认值"))

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接对话框按钮、搜索框和 ViewModel 信号。"""
        # ── 按钮 ──
        self.ui.Ok_pb.clicked.connect(self._on_ok)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Reset_pb.clicked.connect(self._on_reset)
        self.ui.AddPreset_pb.clicked.connect(self._on_add_preset)
        self.ui.Level_cbb.currentIndexChanged.connect(self._on_level_index_changed)
        self.ui.ToggleAll_pb.clicked.connect(self._on_toggle_all)
        self.ui.Dev_cb.toggled.connect(self._apply_dev_visibility)

        # ── 搜索（去抖：避免每击键都重排上百行）──
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(_SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(
            lambda: self._apply_search(self.ui.Search_le.text())
        )
        self.ui.Search_le.textChanged.connect(lambda _: self._search_timer.start())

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
    # 搜索 / 显示类型
    # ═══════════════════════════════════════════════════════

    def _apply_search(self, text: str) -> None:
        """按关键字过滤参数行，命中的分组自动展开。

        Args:
            text: 搜索框文本；空串表示显示全部。
        """
        self._search_text = text.strip().lower()
        keyword = self._search_text

        for section_name, box in self._section_boxes.items():
            params = self._section_params.get(section_name, [])
            hit = 0
            for param in params:
                visible = self._vm.match_param(param.key, keyword)
                frame = self._row_frames.get(param.key)
                if frame is not None:
                    frame.setVisible(visible)
                if visible:
                    hit += 1

            box.setVisible(hit > 0 or not keyword)
            if keyword and hit:
                box.collapsed = False

        if keyword:
            total = sum(
                1 for key in self._row_frames
                if self._vm.match_param(key, keyword)
            )
            self.ui.Status_l.setText(
                self.tr("匹配 %1 项参数").replace("%1", str(total))
            )
        else:
            self._refresh_status()

    def _apply_dev_visibility(self, visible: bool) -> None:
        """显示或隐藏类型标注。

        Args:
            visible: True 表示显示类型标注。
        """
        for label in self._dev_labels:
            label.setVisible(visible)

    def _on_toggle_all(self) -> None:
        """全部折叠 / 全部展开。"""
        if not self._section_boxes:
            return
        any_expanded = any(not box.collapsed for box in self._section_boxes.values())
        for box in self._section_boxes.values():
            box.collapsed = any_expanded
        self.ui.ToggleAll_pb.setText(
            self.tr("全部展开") if any_expanded else self.tr("全部折叠")
        )

    # ═══════════════════════════════════════════════════════
    # 控件值更新（View → VM 信号接线）
    # ═══════════════════════════════════════════════════════

    def _on_widget_value_changed(self, key: str, raw_value: Any, param_type: str) -> None:
        """控件值变更 → 委托给 ViewModel 处理，并刷新行状态。"""
        self._vm.on_widget_value_changed(key, raw_value, param_type)
        self._refresh_row_state(key)
        self._refresh_status()

    def _on_warning_requested(self, message: str) -> None:
        """ViewModel 警告信号 → 弹窗提示用户。"""
        MessageDialog.warning(self, self.tr("参数提醒"), message)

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
        # 选项可能含 False / None，须与 currentText 一样转成 str 再比较
        str_options = [str(o) for o in options]
        widget.addItems(str_options)
        if current in str_options:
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
        if isinstance(widget, ToggleSwitch):
            widget.setChecked(bool(display))
        elif isinstance(widget, QComboBox):
            widget.setCurrentText(str(display))
        elif isinstance(widget, QSpinBox):
            widget.setValue(int(display))
        elif isinstance(widget, SliderInput):
            widget.setValue(float(display))
        elif isinstance(widget, QDoubleSpinBox):
            widget.setValue(float(display))
        elif isinstance(widget, QLineEdit):
            widget.setText(str(display))
        widget.blockSignals(False)
        self._refresh_row_state(key)

    # ═══════════════════════════════════════════════════════
    # 值 → 显示格式
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _to_display_value(raw: Any, param_def: ParamDef | None) -> Any:
        """将原始值转换为控件可显示的格式。

        - ToggleSwitch / QCheckBox → bool
        - QSpinBox → int
        - QDoubleSpinBox / SliderInput → float
        - QComboBox / QLineEdit → str（list 转为逗号分隔字符串）
        """
        if param_def is None:
            return str(raw) if raw is not None else ""

        wt = param_def.widget_type
        if wt in ("ToggleSwitch", "QCheckBox"):
            return bool(raw)
        elif wt == "QSpinBox":
            return int(raw) if raw is not None else 0
        elif wt in ("SliderInput", "QDoubleSpinBox"):
            return float(raw) if raw is not None else 0.0
        elif wt == "QComboBox":
            # None / False 与 addItems([str(o) ...]) 对齐，quantize 默认项为 "None"
            return str(raw)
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
        """浏览按钮回调 —— 弹出文件或目录选择对话框。

        目录型参数使用目录选择框。文件型参数的过滤器从 ``ParamDef.file_filter`` 读取。
        """
        param_def = self._vm.get_param(param_key)
        if param_def:
            title = self.tr("选择 %1").replace(
                "%1", param_display_name(param_def.key, param_def.name),
            )
        else:
            title = self.tr("选择文件")
        if param_def and param_def.browse_directory:
            file_path = QFileDialog.getExistingDirectory(self, title, "")
        else:
            file_filter = param_def.file_filter if param_def else ""
            if not file_filter:
                file_filter = self.tr("所有文件 (*)")
            file_path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if not file_path:
            return

        # 浏览到的 .pt 必须与当前所选任务一致，不一致则不写入
        if param_key == "model":
            message = self._vm.model_browse_task_message(file_path)
            if message:
                MessageDialog.warning(self, self.tr("模型任务不匹配"), message)
                return

        # 更新控件文本
        if isinstance(widget, QLineEdit):
            widget.setText(file_path)
        elif isinstance(widget, QComboBox) and widget.isEditable():
            widget.setEditText(file_path)

        # 通知 ViewModel 值已变更
        param_type = param_def.param_type if param_def else "string"
        self._on_widget_value_changed(param_key, file_path, param_type)

    # ═══════════════════════════════════════════════════════
    # 信号槽
    # ═══════════════════════════════════════════════════════

    def _on_ok(self) -> None:
        """确认按钮：先做提交前校验。

        - error：展开并定位到出错的参数，弹窗提示后停留在参数对话框
        - warning：询问是否继续，仅选择「是」才提交
        - 导出：实验 weights 里已有同名产物时，询问是否覆盖
        """
        self._commit_line_edits()
        result = self._vm.validate()
        if result.errors:
            self._focus_error_params(result.error_params)
            MessageDialog.critical(
                self, self.tr("参数错误"), "\n".join(result.errors),
            )
            return
        if result.warnings:
            choice = MessageDialog.question(
                self,
                self.tr("参数提醒"),
                "\n".join(result.warnings) + "\n\n" + self.tr("是否继续？"),
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if choice != QDialogButtonBox.StandardButton.Yes:
                return
        if not self._confirm_export_overwrite():
            return
        self.accept()
        self.done(1)

    def _commit_line_edits(self) -> None:
        """把还没失焦的输入框写回 ViewModel。

        文件名一类的输入框只在 ``editingFinished`` 时通知 ViewModel。
        用户改完直接点确定时，焦点还在输入框上，后台值仍是旧的。
        """
        for key, widget in self._param_widgets.items():
            if not isinstance(widget, QLineEdit):
                continue
            param = self._vm.get_param(key)
            if param is None:
                continue
            text = widget.text()
            current = self._vm.get_value(key)
            current_text = "" if current is None else str(current)
            if text != current_text:
                self._on_widget_value_changed(key, text, param.param_type)

    def _confirm_export_overwrite(self) -> bool:
        """导出时若实验里已有同名产物，询问是否覆盖。

        Returns:
            True 表示可以继续。非导出、没有同名文件、或用户选择覆盖时为 True。
        """
        paths = self._vm.existing_export_paths()
        if not paths:
            return True
        shown = "\n".join(Path(path).name for path in paths)
        choice = MessageDialog.question(
            self,
            self.tr("覆盖已有模型"),
            self.tr(
                "当前实验的 weights 目录里已有同名导出模型：\n%1\n\n是否覆盖？"
            ).replace("%1", shown),
            buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
        )
        return choice == QDialogButtonBox.StandardButton.Yes

    def _focus_error_params(self, error_params: dict[str, str]) -> None:
        """展开出错参数所在分组并滚动、聚焦到该控件。

        Args:
            error_params: 错误消息 → 参数键映射（可能为空）。
        """
        if not error_params:
            return
        key = next(iter(error_params))
        target_widget = self._param_widgets.get(key)
        frame = self._row_frames.get(key)
        if frame is None or self._scroll_area is None:
            return

        # 先清空搜索，保证目标行未被过滤隐藏
        if self._search_text:
            self.ui.Search_le.clear()
            self._apply_search("")

        for box in self._section_boxes.values():
            if box.isAncestorOf(frame):
                box.collapsed = False
                QTimer.singleShot(0, lambda b=box, f=frame: self._scroll_to_top(b))
                break

        if target_widget is not None:
            target_widget.setFocus()
        _flash_frame(frame)

    def _on_cancel(self) -> None:
        """取消按钮：询问用户是否保存修改后再关闭。

        选择「是」：标记 save_on_cancel，调用方保存参数但不执行操作。
        选择「否」：不保存直接关闭。
        """
        result = MessageDialog.question(
            self,
            self.tr("提示"),
            self.tr("是否保存当前已编辑参数"),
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
        self.ui.Status_l.setText(self.tr("已恢复全部默认值"))

    def _on_reset_param(self, key: str) -> None:
        """行内「恢复默认」按钮：只重置单个参数。

        默认值可以为 ``None``（如冻结层数为空），仍须把控件清空，
        不能把 ``None`` 当成重置失败。

        Args:
            key: 参数键名。
        """
        if self._vm.get_param(key) is None:
            return
        default = self._vm.reset_param(key)
        self._on_set_value(key, default)
        self._refresh_row_state(key)
        self._refresh_status()

    def _on_level_index_changed(self, _index: int) -> None:
        """经验等级下拉框切换 → 直接委托给 ViewModel。

        等级只控制参数可见范围，不重置任何值：当前 ``_values`` 原样保留，
        切到更高等级时刚在低等级里设置的参数仍可见、值不变；切回更低等级
        只是隐藏多出来的参数，值也不丢。因此无需再弹窗询问是否保存。
        下拉显示为译文，``currentData()`` 仍是中文落盘值。
        """
        level = self.ui.Level_cbb.currentData()
        if not level or level == self._vm.level:
            return
        self._vm.set_level(str(level))

    def _on_nav_select(self, item: QListWidgetItem) -> None:
        """导航列表点击 → 展开折叠分组并滚动到顶部。

        重复点击同一项也会再次跳转。若目标 CollapsibleBox
        处于折叠状态，先展开再滚动。
        """
        if self._scroll_area is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if data is None or data.get("type") != "section":
            return

        target = self._section_boxes.get(data["key"])
        if target is None:
            return
        if target.collapsed:
            target.collapsed = False
        self._scroll_to_top(target)

    def _on_scroll_changed(self, value: int) -> None:
        """滚动参数区时同步左侧导航高亮到最上方的可见分组。

        Args:
            value: 垂直滚动条当前值（未直接使用，靠坐标反查）。
        """
        content = self._scroll_area.widget() if self._scroll_area else None
        if content is None:
            return
        current: str | None = None
        for name, box in self._section_boxes.items():
            if not box.isVisible():
                continue
            pos = box.mapTo(content, QPoint(0, 0))
            if pos.y() <= value + 8:
                current = name
            else:
                break
        if current is None:
            current = next(iter(self._section_boxes), None)
        if current is None:
            return

        nav = self.ui.Nav_lw
        for row in range(nav.count()):
            item = nav.item(row)
            data = item.data(Qt.ItemDataRole.UserRole) if item else None
            if data and data.get("key") == current:
                if nav.currentRow() != row:
                    nav.blockSignals(True)
                    nav.setCurrentRow(row)
                    nav.blockSignals(False)
                return

    def _scroll_to_top(self, target: QWidget) -> None:
        """将目标 widget 滚动到 QScrollArea 可视区域顶部。

        使用坐标映射 + 直接设置滚动条值，确保目标始终对齐到顶部，
        避免 ``ensureWidgetVisible`` 在目标较大时居中显示的问题。
        """
        content = self._scroll_area.widget() if self._scroll_area else None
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

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """阻止回车键关闭对话框（防止误操作），但允许搜索框内回车。

        Args:
            event: 键盘事件。
        """
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if isinstance(self.focusWidget(), QLineEdit):
                super().keyPressEvent(event)
            return
        super().keyPressEvent(event)


# ═══════════════════════════════════════════════════════
# 模块级辅助函数
# ═══════════════════════════════════════════════════════

def _format_preset_value(value: Any) -> str:
    """把预设变更里的参数值格式化为确认框可读文本。

    Args:
        value: 原始参数值。

    Returns:
        简短字符串；``None`` 显示为「空」，布尔用 True/False，列表用逗号拼接。
    """
    if value is None:
        return tr("Param", "空")
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, list):
        return ",".join(str(x) for x in value) if value else "[]"
    text = str(value)
    if len(text) > 40:
        return text[:37] + "..."
    return text


def _repolish(widget: QWidget) -> None:
    """强制重新应用 QSS，使动态属性（如 ``modified``）立即生效。

    Args:
        widget: 目标控件。
    """
    style = widget.style()
    if style is None:
        return
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _flash_frame(frame: QFrame) -> None:
    """短暂高亮一个参数行，提示用户校验出错的位置。

    Args:
        frame: 参数行 QFrame。
    """
    frame.setProperty("state", "error")
    _repolish(frame)

    def _clear() -> None:
        frame.setProperty("state", "")
        _repolish(frame)

    QTimer.singleShot(1600, _clear)

