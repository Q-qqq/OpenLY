"""项目启动 View —— Start 对话框的薄包装。

继承 ``FramelessDialog``，委托 ``StartViewModel``。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox

from openly.modules.projects.views import startQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog, InputDialog
from openly.modules.projects.viewmodels.start_vm import StartViewModel


class StartView(FramelessDialog):
    """项目选择/创建对话框。

    委托所有业务逻辑给 ``StartViewModel``，仅负责 UI 和信号连接。
    """

    def __init__(self, view_model: StartViewModel, parent=None) -> None:
        super().__init__(parent)
        self.vm = view_model
        self.ui = startQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        # 加载已有项目列表
        self._populate_projects()
        self._connect()

    def _populate_projects(self) -> None:
        """从 ViewModel 加载已有项目到列表。"""
        self.ui.Projs_lw.clear()
        for p in self.vm.project_paths:
            if Path(p).exists():
                self.ui.Projs_lw.addItem(p)

    def _connect(self) -> None:
        """连接 UI 控件到 ViewModel。"""
        self.ui.Projs_lw.doubleClicked.connect(self._on_open_project)
        self.ui.Projs_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.ui.Projs_lw.customContextMenuRequested.connect(self._on_context_menu)
        self.ui.Create_proj_pb.clicked.connect(self._on_create)
        self.ui.Open_proj_pb.clicked.connect(self._on_open_extra)
        self.ui.Browse_proj_dir_pb.clicked.connect(self._on_browse)

    def _on_browse(self) -> None:
        d = self.vm.browse_new_directory(self)
        if d:
            self.ui.Proj_dir_le.setText(d)
            self.ui.Proj_name_le.setText(Path(d).name)

    def _on_create(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not project:
            return
        sub = glob.glob(f"{project}\\*")
        import glob
        if sub:
            MessageDialog.warning(self, "警告", f"{project} 路径下存在其他文件，请重新选择空白文件夹")
            return

        task, ok = InputDialog.get_item(
            self, "初始任务", "选择项目任务",
            ["classify", "detect", "segment", "pose", "obb"], 0, False,
        )
        if not ok:
            return

        if self.vm.new_project(project, task):
            self.done(1)

    def _on_open_project(self, index) -> None:
        item = self.ui.Projs_lw.item(index.row())
        proj = item.text()
        if not self.vm.validate_project(proj):
            ans = MessageDialog.information(
                self, "提示", f"{proj} 不是一个完整的项目，是否将其删除？",
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans == QDialogButtonBox.StandardButton.Yes:
                self.vm.remove_project(proj)
                self._populate_projects()
            return

        if self.vm.open_project(proj):
            self.done(1)

    def _on_open_extra(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not Path(project).exists():
            MessageDialog.warning(self, "警告", f"{project} 路径不存在")
            return
        if not self.vm.validate_project(project):
            MessageDialog.warning(self, "警告", f"{project} 不是完整的项目")
            return

        if self.vm.open_project(project):
            self._populate_projects()
            self.done(1)

    def _on_context_menu(self, pos) -> None:
        item = self.ui.Projs_lw.itemAt(pos)
        if item is None:
            return
        from PySide6.QtWidgets import QMenu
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
                self.vm.remove_project(proj)
                self._populate_projects()
