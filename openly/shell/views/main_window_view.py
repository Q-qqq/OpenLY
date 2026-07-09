"""主窗口 View —— 加载 workspaceQT.ui 布局的薄包装。

继承 ``MainWindow``（frameless 基类），加载 ``workspaceQT_ui.Ui_MainWindow``。
提供嵌入式面板的插入 API 和按钮属性访问器。
"""

from __future__ import annotations

from PySide6.QtWidgets import QGridLayout, QWidget

from openly.ui.framework.base_window import MainWindow


class MainWindowView(MainWindow):
    """Shell 主窗口 View，加载 workspaceQT.ui 布局。

    提供方法将各模块面板嵌入到 UI 的对应容器中。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("OpenLYMainWindow")

        # 加载 workspaceQT.ui 设计
        from openly.shell.views.workspaceQT_ui import Ui_MainWindow

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 初始化 frameless 窗口（标题栏、min/max/close 按钮）
        self.init()

    # ═══════════════════════════════════════════════════════
    # 嵌入式面板 API
    # ═══════════════════════════════════════════════════════

    def embed_annotation_panel(self, widget: QWidget) -> None:
        """将标注面板插入 Source_show_f 容器。"""
        source_frame = self.ui.Source_show_f
        layout = source_frame.layout()
        if layout:
            layout.addWidget(widget)
        else:
            gl = QGridLayout(source_frame)
            gl.setContentsMargins(0, 0, 0, 0)
            gl.addWidget(widget, 0, 0, 1, 1)

        # 隐藏旧的 Classes_lv（已移入 panel 内部）
        if hasattr(self.ui, 'Classes_lv'):
            self.ui.Classes_lv.hide()

    def embed_experiment_view(self, widget: QWidget) -> None:
        """将实验列表插入 Panel_experiments_gb。"""
        layout = self.ui.Panel_experiments_gb.layout()
        if layout:
            layout.addWidget(widget)

    def embed_dataset_view(self, widget: QWidget) -> None:
        """将筛选面板插入 Sift_images_lv 父容器。"""
        if hasattr(self.ui, 'Sift_images_lv'):
            parent = self.ui.Sift_images_lv.parent()
            if parent and parent.layout():
                parent.layout().addWidget(widget)

    def embed_run_view(self, widget: QWidget) -> None:
        """将运行日志面板替换 Show_mes_te。"""
        if hasattr(self.ui, 'Show_mes_te'):
            out_parent = self.ui.Show_mes_te.parent()
            if out_parent and out_parent.layout():
                idx = out_parent.layout().indexOf(self.ui.Show_mes_te)
                self.ui.Show_mes_te.hide()
                out_parent.layout().insertWidget(idx, widget)

    # ═══════════════════════════════════════════════════════
    # 按钮属性访问器
    # ═══════════════════════════════════════════════════════

    @property
    def train_button(self):
        return self.ui.Train_pb

    @property
    def val_button(self):
        return self.ui.Val_pb

    @property
    def predict_button(self):
        return self.ui.Predict_pb

    @property
    def export_button(self):
        return self.ui.Export_pb

    @property
    def progress_bar(self):
        return self.ui.Train_progressbar

    # ═══════════════════════════════════════════════════════
    # 标题栏
    # ═══════════════════════════════════════════════════════

    def set_title(self, title: str) -> None:
        """设置标题栏文本。"""
        self.ui.Title_l.setText(title)
