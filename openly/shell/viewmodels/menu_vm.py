"""菜单栏 ViewModel —— 文件/编辑/视图/管理菜单与语言切换。

从 ``APP.Ops.menubar.MenuTool(QObject)`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMenu, QMenuBar, QSizePolicy

from openly.core.observable import Observable
from openly.share.i18n import LANG_EN, LANG_ZH_CN


class MenuToolViewModel(Observable):
    """应用菜单栏的 ViewModel。

    Signals:
        open_experiment_requested: 请求打开实验 (experiment_name).
        load_dataset_requested: 请求打开加载数据集弹窗.
        export_dataset_requested: 请求打开导出数据集弹窗.
        manage_classes_requested: 请求打开种类管理弹窗.
        add_not_train_requested: 请求添加非训练图像 (file_paths).
        style_changed: 请求切换主题 (style_name).
        language_changed: 请求切换界面语言 (language_code).
        view_panel_toggled: 视图菜单切换面板显隐 (panel_key, visible)。
            panel_key 为 experiment / train / sift。
        show_start_requested: 请求显示开始界面.
        exit_requested: 请求退出应用.
    """

    open_experiment_requested = Signal(str)
    load_dataset_requested = Signal()
    export_dataset_requested = Signal()
    manage_classes_requested = Signal()
    add_not_train_requested = Signal(list)
    style_changed = Signal(str)
    language_changed = Signal(str)
    view_panel_toggled = Signal(str, bool)
    show_start_requested = Signal()
    exit_requested = Signal()

    def __init__(
        self,
        style: str = "technology",
        language: str = LANG_ZH_CN,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._style = style
        self._language = language
        self._menubar: QMenuBar | None = None
        self._file_menu: QMenu | None = None
        self._edit_menu: QMenu | None = None
        self._dataset_menu: QMenu | None = None
        self._view_menu: QMenu | None = None
        self._set_menu: QMenu | None = None
        self._styles_menu: QMenu | None = None
        self._lang_menu: QMenu | None = None

    def build_menubar(self, head_layout) -> QMenuBar:
        """构建菜单栏并插入到给定布局。

        Args:
            head_layout: 标题栏 QLayout（菜单栏插入到索引1）。

        Returns:
            构建好的 QMenuBar。
        """
        parent = self.parent()

        # 文件
        self._file_menu = QMenu(parent=parent)
        self.back_start_a = self._file_menu.addAction("")
        self.exit_a = self._file_menu.addAction("")

        # 编辑
        self._edit_menu = QMenu(parent=parent)
        self._dataset_menu = QMenu(parent=self._edit_menu)
        self.add_not_train_a = self._dataset_menu.addAction("")
        self.load_dataset_a = self._dataset_menu.addAction("")
        self.export_dataset_a = self._dataset_menu.addAction("")
        self._edit_menu.addMenu(self._dataset_menu)
        self.manage_classes_a = self._edit_menu.addAction("")

        # 视图（可勾选，与面板当前显隐同步）
        self._view_menu = QMenu(parent=parent)
        self.open_experiment_a = self._view_menu.addAction("")
        self.open_train_a = self._view_menu.addAction("")
        self._view_menu.addSeparator()
        self.open_sift_images_a = self._view_menu.addAction("")
        for action in (
            self.open_experiment_a,
            self.open_train_a,
            self.open_sift_images_a,
        ):
            action.setCheckable(True)
            action.setChecked(True)

        # 管理
        self._set_menu = QMenu(parent=parent)
        self._styles_menu = QMenu(parent=self._set_menu)
        self.style_cute_a = self._styles_menu.addAction("Cute")
        self.style_cute_a.setCheckable(True)
        self.style_technology_a = self._styles_menu.addAction("Technology")
        self.style_technology_a.setCheckable(True)
        self._set_menu.addMenu(self._styles_menu)

        if self._style == "cute":
            self.style_cute_a.setChecked(True)
        else:
            self.style_technology_a.setChecked(True)

        # 语言：主菜单 Language，子项文案固定不随界面语言互译
        self._lang_menu = QMenu("Language", parent=parent)
        self.lang_en_a = self._lang_menu.addAction("English")
        self.lang_en_a.setCheckable(True)
        self.lang_zh_a = self._lang_menu.addAction("Simple Chinese")
        self.lang_zh_a.setCheckable(True)
        self._sync_language_checks()

        menubar = QMenuBar(parent=parent)
        menubar.setObjectName("Head_menubar")
        menubar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        menubar.addMenu(self._file_menu)
        menubar.addMenu(self._edit_menu)
        menubar.addMenu(self._view_menu)
        menubar.addMenu(self._set_menu)
        menubar.addMenu(self._lang_menu)
        menubar.setMinimumHeight(30)

        head_layout.insertWidget(1, menubar)
        self._menubar = menubar
        self.retranslate()

        # ── 信号连接 ──
        self.load_dataset_a.triggered.connect(self._on_load_dataset)
        self.export_dataset_a.triggered.connect(self._on_export_dataset)
        self.manage_classes_a.triggered.connect(self._on_manage_classes)
        self.exit_a.triggered.connect(lambda: self.exit_requested.emit())
        self.back_start_a.triggered.connect(lambda: self.show_start_requested.emit())
        self.style_cute_a.triggered.connect(lambda: self._on_style_changed("cute"))
        self.style_technology_a.triggered.connect(
            lambda: self._on_style_changed("technology")
        )
        self.lang_zh_a.triggered.connect(lambda: self._on_language_changed(LANG_ZH_CN))
        self.lang_en_a.triggered.connect(lambda: self._on_language_changed(LANG_EN))
        self.add_not_train_a.triggered.connect(self._on_add_not_train)
        self.open_experiment_a.triggered.connect(
            lambda checked: self.view_panel_toggled.emit("experiment", checked)
        )
        self.open_train_a.triggered.connect(
            lambda checked: self.view_panel_toggled.emit("train", checked)
        )
        self.open_sift_images_a.triggered.connect(
            lambda checked: self.view_panel_toggled.emit("sift", checked)
        )

        return menubar

    def retranslate(self) -> None:
        """按当前语言刷新菜单标题，不重建菜单。"""
        if self._file_menu is None:
            return
        self._file_menu.setTitle(self.tr("文件"))
        self.back_start_a.setText(self.tr("返回开始界面"))
        self.exit_a.setText(self.tr("退出"))

        self._edit_menu.setTitle(self.tr("编辑"))
        self._dataset_menu.setTitle(self.tr("数据集"))
        self.add_not_train_a.setText(self.tr("添加"))
        self.load_dataset_a.setText(self.tr("加载"))
        self.export_dataset_a.setText(self.tr("导出"))
        self.manage_classes_a.setText(self.tr("种类"))

        self._view_menu.setTitle(self.tr("视图"))
        self.open_experiment_a.setText(self.tr("实验操作面板"))
        self.open_train_a.setText(self.tr("训练面板"))
        self.open_sift_images_a.setText(self.tr("筛选图像面板"))

        self._set_menu.setTitle(self.tr("管理"))
        self._styles_menu.setTitle(self.tr("主题"))

    def _sync_language_checks(self) -> None:
        """按 ``_language`` 同步勾选状态。"""
        is_en = self._language == LANG_EN
        self.lang_zh_a.setChecked(not is_en)
        self.lang_en_a.setChecked(is_en)

    # ── 内部槽 ──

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

    def _on_language_changed(self, language: str) -> None:
        self._language = language
        self._sync_language_checks()
        self.language_changed.emit(language)

    def _on_add_not_train(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        from openly.share import IMG_FORMATS
        files, _ = QFileDialog.getOpenFileNames(
            self.parent(), self.tr("选择需要添加的文件"),
            filter=f"Image files (*.{' *.'.join(IMG_FORMATS)})",
        )
        if files:
            self.add_not_train_requested.emit(files)
