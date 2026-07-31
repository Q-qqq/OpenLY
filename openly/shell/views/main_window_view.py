"""主窗口 View —— Shell 层 VM 管理中心。

初始化时接收所有模块 VM 和 View，负责嵌入布局和跨模块信号连线。
VM 之间仅通过 Signal 交互，不进行直接方法调用。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QGridLayout, QVBoxLayout, QWidget

from openly.ui.framework.base_window import MainWindow

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.annotation_vm import AnnotationViewModel
    from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
    from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
    from openly.modules.training.viewmodels.training_vm import TrainingViewModel
    from openly.shell.viewmodels.main_window_vm import MainWindowViewModel
    from openly.shell.viewmodels.menu_vm import MenuToolViewModel


class MainWindowView(MainWindow):
    """Shell 主窗口 View，管理所有模块 VM 和 View。

    构造时注入全部 VM，内部创建各模块 View 并嵌入布局。
    VM 之间仅通过 Signal 通信，不持有彼此引用。
    """

    def __init__(
        self,
        main_vm: MainWindowViewModel,
        annotation_vm: AnnotationViewModel,
        dataset_vm: DatasetViewModel,
        experiment_vm: ExperimentViewModel,
        training_vm: TrainingViewModel,
        menu_vm: MenuToolViewModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("OpenLYMainWindow")

        # ── VM 引用 ──
        self._main_vm = main_vm
        self._annotation_vm = annotation_vm
        self._dataset_vm = dataset_vm
        self._experiment_vm = experiment_vm
        self._training_vm = training_vm
        self._menu_vm = menu_vm

        # 加载 workspaceQT.ui 设计
        from openly.shell.views.workspaceQT_ui import Ui_MainWindow

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 初始化 frameless 窗口（标题栏、min/max/close 按钮）
        self.init()

        # ── 创建模块 View 并嵌入布局 ──
        self._create_module_views()

        # 设置各 UI 块的初始大小
        self._init_splitter_sizes()

        # 跨模块信号连线
        self._wire_all()

        # 构建菜单栏
        self.build_menubar()

    # ═══════════════════════════════════════════════════════
    # 模块 View 创建
    # ═══════════════════════════════════════════════════════

    def _create_module_views(self) -> None:
        """创建各模块 View 并嵌入主窗口布局。"""
        from openly.modules.annotation.views.annotation_panel import AnnotationPanel
        from openly.modules.datasets.views.dataset_view import DatasetView
        from openly.modules.experiments.views.experiment_view import ExperimentView
        from openly.modules.training.views.train_view import TrainView

        # ── 标注面板 ──
        self._annotation_panel = AnnotationPanel(self._annotation_vm)
        self._embed_annotation_panel(self._annotation_panel)

        # ── 数据集筛选面板 ──
        self._dataset_view = DatasetView(self._dataset_vm)
        self._embed_dataset_view(self._dataset_view.widget)

        # ── 实验列表 ──
        self._experiment_view = ExperimentView(self._experiment_vm)
        self._embed_experiment_view(self._experiment_view.widget)

        # ── 训练指标面板 ──
        self._training_view = TrainView(self._training_vm)
        self._embed_metrics_widget(self._training_view)

    def _init_splitter_sizes(self) -> None:
        """设置各 UI 块的初始分割比例。

        垂直方向：工作区占 ~70%，输出面板占 ~30%。
        水平方向：实验面板 18% | 标注画布 58% | 训练面板 24%。
        """
        total_w = self.width()
        total_h = self.height()

        # ── 垂直分割：工作区 / 输出面板 ──
        work_h = int(total_h * 0.70)
        output_h = total_h - work_h
        self.ui.Main_splitter.setSizes([work_h, output_h])

        # ── 水平分割：实验面板 / 标注画布 / 训练面板 ──
        experiment_w = int(total_w * 0.18)
        train_w = int(total_w * 0.24)
        annotation_w = total_w - experiment_w - train_w
        self.ui.Main_hsplitter.setSizes([experiment_w, annotation_w, train_w])

    # ═══════════════════════════════════════════════════════
    # 属性访问（供 application.py 使用）
    # ═══════════════════════════════════════════════════════

    @property
    def main_vm(self):
        """主窗口 ViewModel。"""
        return self._main_vm

    # ═══════════════════════════════════════════════════════
    # 信号连线（集中管理所有跨模块通信）
    # ═══════════════════════════════════════════════════════

    def _wire_all(self) -> None:
        """集中连接所有跨模块信号。VM 之间仅通过 Signal 交互。"""
        mvm = self._main_vm
        dvm = self._dataset_vm
        dv = self._dataset_view
        evm = self._experiment_vm
        tvm = self._training_vm
        mnu = self._menu_vm
        ap = self._annotation_panel
        avm = self._annotation_vm

        # ── 主 VM 项目打开 → 子 VM 按序初始化 ──
        mvm.project_opened.connect(self._on_project_opened)

        # ── 主 VM 项目打开 → View 标题更新 ──
        mvm.project_opened.connect(
            lambda s: self.setTitle(f"OpenLY - {Path(s.name).name}")
        )

        # ── 菜单 → 项目操作 ──
        mnu.new_project_requested.connect(self.show_start_dialog)
        mnu.show_start_requested.connect(self.show_start_dialog)
        mnu.exit_requested.connect(self.close)

        # ── 菜单 → 主题切换 ──
        mnu.style_changed.connect(mvm.on_style_changed)

        # ── 菜单 → 数据集操作 ──
        mnu.add_not_train_requested.connect(dvm.add_images)

        # ── 菜单 → 转换器 ──
        mnu.coco_to_yolo_requested.connect(self._show_coco_converter)
        mnu.voc_to_yolo_requested.connect(self._show_voc_converter)
        mnu.png_to_yolo_requested.connect(self._show_png_converter)

        # ── 实验切换 → 重新加载实验 ──
        evm.experiment_selected.connect(self._on_experiment_changed)

        # ── 类别变更 → 标注刷新 ──
        dvm.classes_changed.connect(avm.on_classes_changed)

        # ── 图像选中 → 标注面板加载 ──
        dvm.selection_changed.connect(avm.on_image_selected)

        # ── 标注变更 → 保存标签 ──
        avm.label_changed.connect(dvm.save_label)

        # ── 标注面板方向键 → 数据集图像切换 ──
        ap.next_image_requested.connect(dv.select_next_image)
        ap.last_image_requested.connect(dv.select_previous_image)

        # ── 训练进度 → 进度条 ──
        tvm.progress_updated.connect(self.on_progress_updated)

    # ═══════════════════════════════════════════════════════
    # 项目打开编排（子 VM 按序初始化）
    # ═══════════════════════════════════════════════════════

    def _on_project_opened(self, proj_settings) -> None:
        """项目打开后按序初始化各子模块。

        初始化顺序：数据集 → 标注面板 → 训练引擎 → 实验列表。

        Args:
            proj_settings: 已加载的项目设置。
        """
        task = str(proj_settings.task)

        # 1. 初始化数据集（数据库 + 刷新）
        self._dataset_vm.on_project_loaded(task)
        self._dataset_vm.refresh()

        # 2. 初始化标注面板（VM 内部清空 + 创建工具，通过 Signal 驱动 View）
        self._annotation_vm.on_project_loaded(task)

        # 3. 初始化训练引擎
        self._training_vm.on_project_loaded(task)

        # 4. 初始化实验列表
        self._experiment_vm.on_project_loaded(proj_settings.name)

    # ═══════════════════════════════════════════════════════
    # 实验切换
    # ═══════════════════════════════════════════════════════

    def _on_experiment_changed(self, exp_settings) -> None:
        """实验切换时重新初始化各模块实验数据。

        Args:
            exp_settings: 新选中的实验设置对象。
        """
        self._dataset_vm.on_experiment_loaded()
        self._training_vm.on_experiment_loaded(level=exp_settings.level)

    # ═══════════════════════════════════════════════════════
    # 菜单栏
    # ═══════════════════════════════════════════════════════

    def build_menubar(self) -> None:
        """构建菜单栏 widget 并插入标题栏布局。"""
        head_layout = self.ui.Head_layout
        self._menu_vm.build_menubar(head_layout)

    # ═══════════════════════════════════════════════════════
    # 启动对话框
    # ═══════════════════════════════════════════════════════

    def show_start_dialog(self) -> None:
        """显示项目启动对话框，成功则打开项目，取消则退出。"""
        if not self._main_vm.manage_projects(self):
            self.close()

    # ═══════════════════════════════════════════════════════
    # 转换器对话框
    # ═══════════════════════════════════════════════════════

    def _show_coco_converter(self) -> None:
        from openly.modules.converter.viewmodels.coco_to_yolo_vm import (
            CocoToYoloViewModel,
        )
        from openly.modules.converter.views.coco_to_yolo_view import CocoToYoloView

        vm = CocoToYoloViewModel(self)
        view = CocoToYoloView(vm, self)
        view.exec()

    def _show_voc_converter(self) -> None:
        from openly.modules.converter.viewmodels.voc_to_yolo_vm import (
            VocToYoloViewModel,
        )
        from openly.modules.converter.views.voc_to_yolo_view import VocToYoloView

        vm = VocToYoloViewModel(self)
        view = VocToYoloView(vm, self)
        view.exec()

    def _show_png_converter(self) -> None:
        from openly.modules.converter.viewmodels.png_to_yolo_vm import (
            PngToYoloViewModel,
        )
        from openly.modules.converter.views.png_to_yolo_view import PngToYoloView

        vm = PngToYoloViewModel(self)
        view = PngToYoloView(vm, self)
        view.exec()

    # ═══════════════════════════════════════════════════════
    # 嵌入式面板（内部使用）
    # ═══════════════════════════════════════════════════════

    def _embed_annotation_panel(self, widget: QWidget) -> None:
        """将标注面板插入 Annotation_f 容器。"""
        annotation_frame = self.ui.Annotation_f
        layout = annotation_frame.layout()
        if layout is None:
            layout = QGridLayout(annotation_frame)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)

    def _embed_experiment_view(self, widget: QWidget) -> None:
        """将实验列表插入 Experiment_f 容器。"""
        experiment_frame = self.ui.Experiment_f
        layout = experiment_frame.layout()
        if layout is None:
            layout = QVBoxLayout(experiment_frame)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)

    def _embed_dataset_view(self, widget: QWidget) -> None:
        """将筛选面板插入 Dataset_f 容器。"""
        self.ui.Sift_f_layout.addWidget(widget)

    def _embed_metrics_widget(self, widget: QWidget) -> None:
        """将指标面板插入 Train_content_f 容器。"""
        container = self.ui.Train_content_f
        layout = container.layout()
        if layout is None:
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)

    # ═══════════════════════════════════════════════════════
    # 进度条
    # ═══════════════════════════════════════════════════════

    @property
    def progress_bar(self):
        return self.ui.Train_progressbar

    def on_progress_updated(self, current: int, total: int, remaining: str) -> None:
        """训练进度更新 → 进度条。

        Args:
            current: 当前进度值。
            total: 总进度值。
            remaining: 剩余时间字符串（H:M:S 或空）。
        """
        bar = self.progress_bar
        if bar is None:
            return
        bar.setMaximum(total)
        if current > 0:
            bar.setValue(current)
        suffix = f"   剩余：{remaining}" if remaining else ""
        bar.setFormat(f"进度：{current}/{total}{suffix}   %p%")

    # ═══════════════════════════════════════════════════════
    # 日志输出（Tip_te）
    # ═══════════════════════════════════════════════════════

    @property
    def _tip_te(self):
        """Tip_te QTextEdit 访问器。"""
        return self.ui.Tip_te

    @staticmethod
    def _clean_color(msg: str) -> str:
        """去除 ANSI 转义序列。"""
        if "\033[0m" in msg:
            msg = msg.replace("\033[0m", "")
            msg = msg.split("\033")[-1]
            msg = msg.split("m", 1)[-1]
        return msg

    def _append_text(
        self, text: str, font_size: int = 11,
        color: QColor | None = None, bold: bool = False,
    ) -> None:
        """向 Tip_te 追加带格式文本。"""
        if not text:
            return
        te = self._tip_te
        if te is None:
            return
        if te.document().lineCount() > 1000:
            te.setPlainText("")

        cursor = te.textCursor()
        cursor.movePosition(QTextCursor.End)

        fmt = QTextCharFormat()
        fmt.setFont(QFont("Consolas", font_size))
        if color:
            fmt.setForeground(color)
        if bold:
            fmt.setFontWeight(QFont.Weight.Bold)

        prefix = "\n" if te.toPlainText() != "" else ""
        cursor.insertText(prefix + text, fmt)
        te.setTextCursor(cursor)
        te.ensureCursorVisible()

    def _on_log_message(self, level: str, msg: str, _ts: str = "") -> None:
        """signal_log_handler.log_emitted → Tip_te 追加日志。

        Args:
            level: 日志级别（INFO / WARNING / ERROR 等）。
            msg: 日志消息文本。
            _ts: 时间戳（忽略，由 _append_text 处理）。
        """
        msg = self._clean_color(msg)
        upper = level.upper()
        if upper in ("WARNING", "WARN"):
            self._append_text(msg, 13, QColor(255, 165, 0))      # 橙色
        elif upper == "ERROR":
            self._append_text(msg, 15, QColor(Qt.GlobalColor.red), True)  # 红色加粗
        else:
            self._append_text(msg, 11)                           # 默认

    # ═══════════════════════════════════════════════════════
    # 标题栏
    # ═══════════════════════════════════════════════════════

    def setTitle(self, title: str) -> None:
        """设置标题栏文本。"""
        self.ui.Title_l.setText(title)
