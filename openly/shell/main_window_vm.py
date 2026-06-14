"""主窗口 ViewModel —— 应用连线中心。

替代 ``APP.Make.trainM.Ui_Train`` (~500行)，创建所有子 ViewModel 并连接跨模块信号。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.shell._container import AppContainer


class MainWindowViewModel(QObject):
    """主窗口的 ViewModel —— 所有子模块的协调者。

    持有所有子 ViewModel/View 和 Model 的引用，
    ``_wire_signals()`` 集中连接跨模块信号。
    """

    project_opened = Signal(str)
    project_closed = Signal()

    def __init__(
        self,
        container: AppContainer,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self._ui = None

        # ── 子 ViewModel ──
        self.start_vm = None
        self.menu_vm = None
        self.experiment_vm = None
        self.dataset_vm = None
        self.sift_vm = None
        self.classes_vm = None
        self.training_vm = None
        self.run_vm = None
        self.painter_vm = None
        self.metrics_vm = None

        # ── 子 View ──
        self.canvas_view = None
        self.annotation_panel = None
        self.experiment_view = None
        self.classes_view = None
        self.sift_view = None
        self.run_view = None
        self.levels_view = None
        self.fastselect_view = None
        self.pencilset_view = None

        # ── Model ──
        self.yolo_model = None

    def set_ui(self, ui) -> None:
        """注入 Qt Designer 生成的 UI 对象。"""
        self._ui = ui

    # ═══════════════════════════════════════════════════════
    # 跨模块信号连接
    # ═══════════════════════════════════════════════════════

    def _wire_signals(self) -> None:
        """连接跨模块信号。

        替代 ``Ui_Train.eventConnect()``（~50 个信号连接）。
        """
        ui = self._ui
        if ui is None:
            return

        # ── 实验 View ↔ ViewModel ──
        if self.experiment_vm and self.experiment_view:
            self.experiment_view.experiment_selected.connect(
                self.experiment_vm.switch_experiment
            )

        # ── 标注画布 → 类别显示（已由 AnnotationPanel 内部处理） ──

        # ── 筛选 View ↔ ViewModel ──
        if self.sift_vm and self.sift_view:
            self.sift_vm.filter_changed.connect(
                self.sift_view._on_filter_changed
            )

        # ── RunView 进度 → QProgressBar ──
        if self.run_view and hasattr(ui, 'ProgressBar'):
            self.run_view.progress_updated.connect(self._on_progress_updated)

        # ── PainterViewModel → 画布（已由 AnnotationPanel 内部处理） ──
        # （_wire_painter 在 AnnotationPanel.__init__ 中完成）

        # ── ClassesViewModel → DatasetModel 持久化 ──
        if self.classes_vm and self.dataset_vm:
            ds_model = getattr(self.dataset_vm, 'model', None)
            if ds_model:
                self.classes_vm.class_added.connect(
                    lambda name, color: ds_model.addClass(name))
                self.classes_vm.class_removed.connect(
                    lambda name: ds_model.deleteClass(
                        ds_model.classes.index(name) if name in ds_model.classes else -1))
                self.classes_vm.class_renamed.connect(
                    lambda old, new: ds_model.renameClass(
                        ds_model.classes.index(old) if old in ds_model.classes else -1, new))
                self.classes_vm.class_reordered.connect(
                    lambda frm, to: ds_model.changeClass(frm, to))
                self.classes_vm.class_inserted.connect(
                    lambda idx, name: ds_model.insertClass(idx, name))

        # ── 数据集 ViewModel 信号 ──
        if self.dataset_vm:
            if hasattr(self.dataset_vm, 'Add_Images_Signal') and self.sift_vm:
                self.dataset_vm.Add_Images_Signal.connect(
                    lambda infos: self.sift_vm._apply_filters()
                )

    # ═══════════════════════════════════════════════════════
    # 项目生命周期
    # ═══════════════════════════════════════════════════════

    def open_project(self, project_path: str) -> None:
        """打开项目并初始化所有子模块。"""
        project_path = str(Path(project_path))
        self.container.bind_project(project_path)

        # 初始化数据集
        if self.dataset_vm:
            self.dataset_vm.init_project(project_path)

        # 初始化筛选
        if self.sift_vm:
            self.sift_vm.bind_dataset(self.dataset_vm)

        # 初始化实验
        if self.experiment_vm:
            pass  # 由 shell 处理实验选择对话框

        # 初始化画布（任务切换）
        if self.annotation_panel:
            task = self.container.proj_settings.init_task
            self.annotation_panel.set_label_by_task(task)

        # 初始化类别面板
        if self.classes_vm and self.dataset_vm:
            ds_model = getattr(self.dataset_vm, 'model', None)
            if ds_model and hasattr(ds_model, 'classes'):
                self.classes_vm.set_class_names(ds_model.classes)

        self.project_opened.emit(project_path)

    def close(self) -> None:
        """关闭项目并清理。"""
        self.project_closed.emit()

    # ═══════════════════════════════════════════════════════

    def _on_progress_updated(self, value: int, fmt: str) -> None:
        """RunView 进度更新 → QProgressBar。"""
        ui = self._ui
        if ui and hasattr(ui, 'ProgressBar'):
            if value > 0:
                ui.ProgressBar.setValue(value)
            ui.ProgressBar.setFormat(fmt)
