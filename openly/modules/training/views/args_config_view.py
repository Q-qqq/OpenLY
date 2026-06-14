"""参数配置 View —— ArgsConfig 对话框的薄包装。

继承 ``FramelessDialog``，接收 ``ArgsConfigViewModel``，委托所有业务逻辑。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from openly.modules.training.views.ArgsQT_ui import Ui_Dialog
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.training.viewmodels.args_config_vm import ArgsConfigViewModel


class ArgsConfigView(FramelessDialog):
    """训练/验证/预测/导出参数配置对话框。

    仅负责 UI 初始化和信号连接，业务逻辑全部委托给 ViewModel。
    """

    def __init__(
        self,
        view_model: ArgsConfigViewModel,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """根据 ViewModel 配置初始化 UI 控件。"""
        self.ui.Dialog_title_l.setText(f"{self.vm.task}: 参数配置 {self.vm.param_group}")

        # 加载配置 schema 并动态创建控件
        schema = self.vm.load_schema()
        if not schema:
            return

        # 获取当前等级应显示的参数
        level = self.vm.exp_settings.get("level", "初学者")
        visible_params = self.vm.get_params_for_level(level)

        # 根据 schema 动态创建参数控件（简化版——完整版需要按 param_type 创建对应控件）
        layout = self.ui.Params_gb.layout()
        if layout is None:
            return

        for param_key in visible_params:
            param_def = self.vm.get_param_definition(param_key)
            if param_def is None:
                continue
            # View 负责控件创建，ViewModel 负责值管理
            # 控件类型由 param_def["type"] 决定
            self._create_param_widget(layout, param_key, param_def)

    def _create_param_widget(self, layout, key: str, param_def: dict) -> None:
        """根据参数定义创建对应的输入控件。"""
        from PySide6.QtWidgets import QLabel, QLineEdit, QComboBox, QCheckBox, QHBoxLayout

        param_type = param_def.get("type", "str")
        default = self.vm.get_value(key)
        label_text = param_def.get("label", key)

        row = QHBoxLayout()
        label = QLabel(label_text)
        row.addWidget(label)

        if param_type in ("int", "float", "str"):
            widget = QLineEdit(str(default) if default is not None else "")
            widget.editingFinished.connect(
                lambda k=key, w=widget, t=param_type: self._on_value_changed(k, w.text(), t)
            )
        elif param_type == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(default))
            widget.stateChanged.connect(
                lambda state, k=key: self.vm.set_value(k, bool(state))
            )
        elif param_type == "list":
            widget = QComboBox()
            options = param_def.get("options", [])
            widget.addItems([str(o) for o in options])
            if default is not None:
                widget.setCurrentText(str(default))
            widget.currentTextChanged.connect(
                lambda text, k=key: self.vm.set_value(k, text)
            )
        else:
            widget = QLineEdit(str(default) if default is not None else "")

        row.addWidget(widget)
        layout.addLayout(row)

    def _on_value_changed(self, key: str, text: str, param_type: str) -> None:
        """控件值变更时同步到 ViewModel。"""
        value = self.vm.parse_value(text, param_type)
        self.vm.set_value(key, value)

    def _connect_signals(self) -> None:
        """连接 UI 按钮到 ViewModel。"""
        self.ui.Ok_pb.clicked.connect(self._on_ok)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Reset_pb.clicked.connect(self._on_reset)

    def _on_ok(self) -> None:
        self.vm.accept()
        self.done(1)

    def _on_cancel(self) -> None:
        self.vm.cancel()
        self.done(0)

    def _on_reset(self) -> None:
        """重置参数到默认值。"""
        self.vm._experiment_config = {}
        self.vm._values = {}
        # 重建 UI
        self._setup_ui()

    def exec(self) -> tuple[bool, dict]:
        """显示对话框并返回 (确认状态, 参数值)。

        Returns:
            ``(is_accepted, values_dict)`` 元组。
        """
        super().exec()
        return self.vm.is_accepted, self.vm.get_values()

    def keyPressEvent(self, event) -> None:
        """阻止回车键关闭对话框。"""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            return
        super().keyPressEvent(event)
