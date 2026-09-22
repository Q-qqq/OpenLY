"""菜单栏 ViewModel —— 文件/编辑/视图/工具/设置菜单。

从 ``APP.Ops.menubar.MenuTool(QObject)`` 迁移。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMenu, QMenuBar, QSizePolicy

from openly.core.observable import Observable


class MenuToolViewModel(Observable):
    """应用菜单栏的 ViewModel。

    Signals:
        new_project_requested: 请求新建项目 (project_path).
        open_project_requested: 请求打开项目 (project_path).
        open_experiment_requested: 请求打开实验 (experiment_name).
        load_dataset_requested: 请求打开加载数据集弹窗.
        export_dataset_requested: 请求打开导出数据集弹窗.
        manage_classes_requested: 请求打开种类管理弹窗.
        add_not_train_requested: 请求添加非训练图像 (file_paths).
        style_changed: 请求切换主题 (style_name).
        voc_to_yolo_requested: 请求打开 VOC→YOLO 转换器.
        coco_to_yolo_requested: 请求打开 COCO→YOLO 转换器.
        png_to_yolo_requested: 请求打开 PNG→YOLO 转换器.
        show_start_requested: 请求显示开始界面.
        exit_requested: 请求退出应用.
    """

    new_project_requested = Signal(str)
    open_project_requested = Signal(str)
    open_experiment_requested = Signal(str)
    load_dataset_requested = Signal()
    export_dataset_requested = Signal()
    manage_classes_requested = Signal()
    add_not_train_requested = Signal(list)
    style_changed = Signal(str)
    voc_to_yolo_requested = Signal()
    coco_to_yolo_requested = Signal()
    png_to_yolo_requested = Signal()
    show_start_requested = Signal()
    exit_requested = Signal()

    def __init__(
        self,
        style: str = "technology",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._style = style

    def build_menubar(self, head_layout) -> QMenuBar:
        """构建菜单栏并插入到给定布局。

        Args:
            head_layout: 标题栏 QLayout（菜单栏插入到索引1）。

        Returns:
            构建好的 QMenuBar。
        """
        parent = self.parent()

        # 文件
        file_menu = QMenu("文件", parent=parent)
        self.new_project_a = file_menu.addAction("新建")
        self.open_project_a = file_menu.addAction("打开")
        file_menu.addSeparator()
        self.back_start_a = file_menu.addAction("返回开始界面")
        self.exit_a = file_menu.addAction("退出")

        # 编辑
        edit_menu = QMenu("编辑", parent=parent)
        dataset_menu = QMenu("数据集", parent=edit_menu)
        self.add_not_train_a = dataset_menu.addAction("添加")
        self.load_dataset_a = dataset_menu.addAction("加载")
        self.export_dataset_a = dataset_menu.addAction("导出")
        edit_menu.addMenu(dataset_menu)
        self.manage_classes_a = edit_menu.addAction("种类")

        # 视图
        view_menu = QMenu("视图", parent=parent)
        self.open_experiment_a = view_menu.addAction("实验操作面板")
        self.open_plot_a = view_menu.addAction("结果绘图面板")
        view_menu.addSeparator()
        self.open_sift_images_a = view_menu.addAction("筛选图像面板")
        self.open_output_a = view_menu.addAction("输出面板")

        # 工具
        tool_menu = QMenu("工具", parent=parent)
        self.voc_to_yolo_a = tool_menu.addAction("VOC转YOLO")
        self.coco_to_yolo_a = tool_menu.addAction("COCO转YOLO")
        self.png_to_yolo_a = tool_menu.addAction("PNG转YOLO")

        # 设置
        set_menu = QMenu("管理", parent=parent)
        styles_menu = QMenu("主题", parent=set_menu)
        self.style_cute_a = styles_menu.addAction("Cute")
        self.style_cute_a.setCheckable(True)
        self.style_technology_a = styles_menu.addAction("Technology")
        self.style_technology_a.setCheckable(True)
        set_menu.addMenu(styles_menu)

        # 初始选中状态
        if self._style == "cute":
            self.style_cute_a.setChecked(True)
        else:
            self.style_technology_a.setChecked(True)

        menubar = QMenuBar(parent=parent)
        menubar.setObjectName("Head_menubar")
        menubar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        menubar.addMenu(file_menu)
        menubar.addMenu(edit_menu)
        menubar.addMenu(view_menu)
        menubar.addMenu(tool_menu)
        menubar.addMenu(set_menu)
        menubar.setMinimumHeight(30)

        head_layout.insertWidget(1, menubar)

        # ── 信号连接 ──
        self.new_project_a.triggered.connect(self._on_new_project)
        self.open_project_a.triggered.connect(self._on_open_project)
        self.load_dataset_a.triggered.connect(self._on_load_dataset)
        self.export_dataset_a.triggered.connect(self._on_export_dataset)
        self.manage_classes_a.triggered.connect(self._on_manage_classes)
        self.exit_a.triggered.connect(lambda: self.exit_requested.emit())
        self.back_start_a.triggered.connect(lambda: self.show_start_requested.emit())
        self.voc_to_yolo_a.triggered.connect(lambda: self.voc_to_yolo_requested.emit())
        self.coco_to_yolo_a.triggered.connect(lambda: self.coco_to_yolo_requested.emit())
        self.png_to_yolo_a.triggered.connect(lambda: self.png_to_yolo_requested.emit())
        self.style_cute_a.triggered.connect(lambda: self._on_style_changed("cute"))
        self.style_technology_a.triggered.connect(lambda: self._on_style_changed("technology"))
        self.add_not_train_a.triggered.connect(self._on_add_not_train)

        return menubar

    # ── 内部槽 ──

    def _on_new_project(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        proj = QFileDialog.getExistingDirectory(self.parent(), "项目文件夹")
        if proj:
            self.new_project_requested.emit(proj)

    def _on_open_project(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        proj = QFileDialog.getExistingDirectory(self.parent(), "项目文件")
        if proj:
            self.open_project_requested.emit(proj)

    def _on_load_dataset(self) -> None:
        """打开加载数据集弹窗（路径在弹窗内选择）。"""
        self.load_dataset_requested.emit()

    def _on_export_dataset(self) -> None:
        """打开导出数据集弹窗（路径与格式在弹窗内选择）。"""
        self.export_dataset_requested.emit()

    def _on_manage_classes(self) -> None:
        """打开种类管理弹窗。"""
        self.manage_classes_requested.emit()

    def _on_style_changed(self, style: str) -> None:
        self._style = style
        if self.style_cute_a.isChecked():
            self.style_technology_a.setChecked(False)
        elif self.style_technology_a.isChecked():
            self.style_cute_a.setChecked(False)
        self.style_changed.emit(style)

    def _on_add_not_train(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        from openly.share import IMG_FORMATS
        files, _ = QFileDialog.getOpenFileNames(
            self.parent(), "选择需要添加的文件",
            filter=f"Image files (*.{' *.'.join(IMG_FORMATS)})",
        )
        if files:
            self.add_not_train_requested.emit(files)
