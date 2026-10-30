"""项目管理 Dialog —— 创建/打开/删除项目。

继承 ``FramelessDialog``，通过 ``MainWindowViewModel`` 中转操作 Model。
提供 ``show_dialog()`` 作为对外唯一入口。
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QListWidgetItem, QMenu, QWidget

from openly.shell.contracts.project_settings import ProjectSettings
from openly.shell.views import startQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog, InputDialog

if TYPE_CHECKING:
    from openly.shell.viewmodels.main_window_vm import MainWindowViewModel


class StartDialog(FramelessDialog):
    """项目管理对话框 —— 创建/打开/删除项目。"""

    def __init__(self, vm: MainWindowViewModel, parent: QWidget | None = None) -> None:
        """初始化对话框。

        Args:
            vm: MainWindowViewModel 实例，作为 Model 操作的中转层。
            parent: 父窗口。
        """
        super().__init__(parent)
        self._vm = vm

        self.ui = startQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        # 设置项目列表与右侧内容区的初始比例（左 40% / 右 60%）
        self.ui.Proj_splitter.setSizes([370, 570])

        # 项目列表项间距（原 QSS margin: 8px 0）
        self.ui.Projs_lw.setSpacing(8)
        # 启用 hover 支持（QSS :hover 伪状态需要）
        self.ui.Projs_lw.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.ui.Projs_lw.setMouseTracking(True)

        self._populate_projects()
        self._connect()

    # =============================================================
    # 静态工厂 —— 对外唯一入口
    # =============================================================

    @staticmethod
    def show_dialog(vm: MainWindowViewModel, parent: QWidget | None = None) -> tuple[int, str]:
        """显示项目管理对话框。

        Args:
            vm: MainWindowViewModel 实例。
            parent: 父窗口。

        Returns:
            ``(result_code, project_path)`` 元组。
            result_code: 1 表示成功选择了项目，0 表示取消。
            project_path: 选中的项目路径（取消时为空字符串）。
        """
        view = StartDialog(vm, parent)
        result = view.exec()
        project_path = vm.current_project if result == 1 else ""
        return result, project_path

    # =============================================================
    # 项目 CRUD
    # =============================================================

    def _new_project(self, project_path: str, task: str = "detect") -> bool:
        """创建新项目。"""
        proj = self._vm.create_project(project_path, task)
        return proj is not None

    def _open_project(self, project_path: str) -> ProjectSettings | None:
        """打开已有项目。

        Returns:
            加载的 ProjectSettings 实例，失败时返回 None。
        """
        return self._vm.load_project(project_path)

    def _remove_project(self, project_path: str) -> bool:
        """删除项目（从列表和磁盘）。"""
        return self._vm.delete_project(project_path, from_disk=True)

    def _validate_project(self, project_path: str) -> bool:
        """检查项目路径是否为有效的 OpenLY 项目。"""
        return self._vm.validate_project(project_path)

    # =============================================================
    # UI 逻辑
    # =============================================================

    def _populate_projects(self) -> None:
        self.ui.Projs_lw.clear()
        for p in self._vm.valid_project_paths:
            if Path(p).exists():
                item = QListWidgetItem(p)
                # 原 QSS height:30px + padding:15px*2 + margin:8px → 总高约 68px
                item.setSizeHint(QSize(0, 68))
                self.ui.Projs_lw.addItem(item)

    def _connect(self) -> None:
        self.ui.Projs_lw.doubleClicked.connect(self._on_open_project)
        self.ui.Projs_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.ui.Projs_lw.customContextMenuRequested.connect(self._on_context_menu)
        self.ui.Create_proj_pb.clicked.connect(self._on_create)
        self.ui.load_proj.clicked.connect(self._on_load_proj)
        self.ui.Browse_proj_dir_pb.clicked.connect(self._on_browse)

    def _on_browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择项目文件夹")
        if d:
            self.ui.Proj_dir_le.setText(d)
            self.ui.Proj_name_le.setText(Path(d).name)

    def _on_create(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not project:
            MessageDialog.warning(self, "警告", f"le 项目路径为空，请选择项目文件夹")
            return
        sub = glob.glob(f"{project}\\*")
        if sub:
            MessageDialog.warning(self, "警告", f"{project} 路径下存在其他文件，请重新选择空白文件夹")
            return

        task, ok = InputDialog.get_item(
            self, "检测任务", "选择项目任务",
            ["classify", "detect", "segment", "yoloe", "semantic", "pose", "obb"], 0, False,
        )
        if not ok:
            return

        if self._new_project(project, task):
            self.done(1)

    def _on_open_project(self, index) -> None:
        item = self.ui.Projs_lw.item(index.row())
        proj = item.text()
        if not self._validate_project(proj):
            ans = MessageDialog.information(
                self, "提示", f"{proj} 不是一个完整的项目，是否将其删除？",
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans == QDialogButtonBox.StandardButton.Yes:
                self._remove_project(proj)
                self._populate_projects()
            return

        if self._open_project(proj):
            self.done(1)

    def _on_load_proj(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not Path(project).exists():
            MessageDialog.warning(self, "警告", f"{project} 路径不存在")
            return
        if not self._validate_project(project):
            MessageDialog.warning(self, "警告", f"{project} 不是完整的项目")
            return

        if self._open_project(project):
            self._populate_projects()

    def _on_context_menu(self, pos) -> None:
        item = self.ui.Projs_lw.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        del_action = menu.addAction("删除")
        action = menu.exec(self.ui.Projs_lw.mapToGlobal(pos))
        if action == del_action:
            proj = item.text()
            ans = MessageDialog.information(
                self, "提示", f"是否删除项目 {proj}？\n此操作不可恢复",
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans == QDialogButtonBox.StandardButton.Yes:
                self._remove_project(proj)
                self._populate_projects()
