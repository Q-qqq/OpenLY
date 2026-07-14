"""主窗口 View —— 加载 workspaceQT.ui 布局的薄包装。

继承 ``MainWindow``（frameless 基类），加载 ``workspaceQT_ui.Ui_MainWindow``。
提供嵌入式面板的插入 API、项目对话框和服务面板的创建。
"""

from __future__ import annotations

from pathlib import Path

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

    def embed_metrics_widget(self, widget: QWidget) -> None:
        """将指标面板插入 Metrics_container_f 容器。"""
        container = self.ui.Metrics_container_f
        layout = container.layout()
        if layout:
            layout.addWidget(widget)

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

    # ═══════════════════════════════════════════════════════
    # 面板创建（从 application._create_views 迁移）
    # ═══════════════════════════════════════════════════════

    def create_views(self, container, vm) -> None:
        """创建所有嵌入式 View 并插入主窗口布局。

        Args:
            container: AppContainer，持有所有模块 Service。
            vm: MainWindowViewModel，用于设置 View 引用。
        """
        c = container

        # ── 标注面板（中央图像显示区 + 工具栏 + 类别面板） ──
        panel = c.annotation_service.get_widget()
        vm.annotation_panel = panel
        vm.canvas_view = panel
        self.embed_annotation_panel(panel)

        # ── 实验面板 ──
        exp_widget = c.experiment_service.get_widget()
        vm.experiment_view = c.experiment_service._view  # 过渡：保留 View 引用
        self.embed_experiment_view(exp_widget)

        # ── 筛选面板 ──
        dataset_widget = c.dataset_service.get_widget()
        vm.dataset_view = c.dataset_service._dataset_view  # 过渡：保留 View 引用
        self.embed_dataset_view(dataset_widget)

        # ── 运行日志面板 ──
        run_view = c.training_service.create_run_view(self)
        vm.run_view = run_view  # 过渡：保留 View 引用（LOGGER 桥接用）
        self.embed_run_view(run_view.widget)

        # ── 指标面板 ──
        train_view = c.training_service.create_train_view(self)
        self.embed_metrics_widget(train_view)

    # ═══════════════════════════════════════════════════════
    # 训练按钮连接
    # ═══════════════════════════════════════════════════════

    def _connect_training_buttons(self, vm) -> None:
        """连接训练/验证/预测/导出按钮到 ViewModel 方法。

        Args:
            vm: MainWindowViewModel，持有训练操作方法。
        """
        ui = self.ui

        if hasattr(ui, 'Train_pb'):
            ui.Train_pb.clicked.connect(vm._on_train)
        if hasattr(ui, 'Val_pb'):
            ui.Val_pb.clicked.connect(vm._on_val)
        if hasattr(ui, 'Predict_pb'):
            ui.Predict_pb.clicked.connect(vm._on_predict)
        if hasattr(ui, 'Export_pb'):
            ui.Export_pb.clicked.connect(vm._on_export)

    # ═══════════════════════════════════════════════════════
    # 对话框
    # ═══════════════════════════════════════════════════════

    def show_start_dialog(self, app_settings, vm) -> None:
        """显示项目管理对话框。

        Args:
            app_settings: 应用设置。
            vm: MainWindowViewModel，成功后调用其 open_project。
        """
        from openly.shell.views.start_dialog import StartDialog

        result, proj_path = StartDialog.show_dialog(app_settings, self)
        if result == 1 and proj_path:
            vm.open_project(proj_path)
            self.setTitle(f"OpenLY - {Path(proj_path).name}")

    def show_coco_converter(self, container) -> None:
        """显示 COCO→YOLO 转换器对话框。"""
        container.converter_service.show_coco_dialog(self)

    def show_voc_converter(self, container) -> None:
        """显示 VOC→YOLO 转换器对话框。"""
        container.converter_service.show_voc_dialog(self)

    def show_png_converter(self, container) -> None:
        """显示 PNG→YOLO 转换器对话框。"""
        container.converter_service.show_png_dialog(self)
