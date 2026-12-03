"""项目管理 Dialog —— 创建/打开/删除项目。

继承 ``FramelessDialog``，通过 ``MainWindowViewModel`` 中转操作 Model。
提供 ``show_dialog()`` 作为对外唯一入口。
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QListWidgetItem, QMenu, QWidget

from openly.share.enums.tasks import task_display_name
from openly.shell.contracts.project_settings import ProjectSettings
from openly.shell.views import startQT_ui
from openly.shell.views.project_delegate import TASK_TEXT_ROLE, ProjectDelegate
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog, InputDialog

if TYPE_CHECKING:
    from openly.shell.viewmodels.main_window_vm import MainWindowViewModel

# 创建项目可选任务，顺序即下拉框顺序。界面文案走 task_display_name：
# 中文用「图像分类」等名称，英文不直译，直接显示任务标识。
_CREATE_TASKS: tuple[str, ...] = (
    "classify",
    "detect",
    "segment",
    "yoloe",
    "semantic",
    "pose",
    "obb",
)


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

        # 自绘路径 + 右下角任务类型徽章；背景/选中仍由主题 QSS 控制
        self.ui.Projs_lw.setItemDelegate(ProjectDelegate(self.ui.Projs_lw))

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

    def _remove_project(self, project_path: str, *, from_disk: bool = True) -> bool:
        """删除项目（从列表和磁盘）。"""
        return self._vm.delete_project(project_path, from_disk=from_disk)

    def _validate_project(self, project_path: str) -> bool:
        """检查项目路径是否为有效的 OpenLY 项目。"""
        return self._vm.validate_project(project_path)

    # =============================================================
    # UI 逻辑
    # =============================================================

    def _populate_projects(self) -> None:
        """填充项目列表。

        磁盘上已失效的项目路径同样会列出（避免用户丢失记录），
        但对应项被禁用，不可选中/双击打开，仅可通过右键菜单移除。
        应用运行根目录不是项目，一律不展示。

        任务类型由 ViewModel 从各项目自己的 ``SETTINGS.json`` 只读获取，
        delegate 负责把「任务类型徽章」画在列表项右下角。
        """
        self.ui.Projs_lw.clear()
        for entry in self._vm.project_entries:
            # 历史版本可能把运行目录误注册为项目，这里直接过滤掉
            if self._vm.is_app_root(entry.path):
                continue

            # 展示文本只放路径；delegate 在禁用项后追加「（路径不存在）」
            item = QListWidgetItem(entry.path)
            # 路径单独存放在 UserRole，避免展示文本参与业务逻辑
            item.setData(Qt.ItemDataRole.UserRole, entry.path)

            if entry.exists:
                task_text = (
                    task_display_name(entry.task)
                    if entry.task
                    else self.tr("任务未知")
                )
                item.setData(TASK_TEXT_ROLE, task_text)
                # 显示名已是任务标识时不再重复括号，例如英文下的 detect
                raw = (
                    f" ({entry.task})"
                    if entry.task and entry.task != task_text
                    else ""
                )
                item.setToolTip(
                    self.tr("%1\n任务类型：%2%3")
                    .replace("%1", entry.path)
                    .replace("%2", task_text)
                    .replace("%3", raw)
                )
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setForeground(QColor("#7d8590"))  # 失效项置灰，与可用项视觉区分
                item.setToolTip(
                    self.tr("项目路径不存在：%1\n可在右键菜单中移除该记录")
                    .replace("%1", entry.path)
                )

            self.ui.Projs_lw.addItem(item)

    def _connect(self) -> None:
        self.ui.Projs_lw.doubleClicked.connect(self._on_open_project)
        self.ui.Projs_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.ui.Projs_lw.customContextMenuRequested.connect(self._on_context_menu)
        self.ui.Create_proj_pb.clicked.connect(self._on_create)
        self.ui.load_proj.clicked.connect(self._on_load_proj)
        self.ui.Browse_proj_dir_pb.clicked.connect(self._on_browse)

    def _on_browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr("选择项目文件夹"))
        if d:
            self.ui.Proj_dir_le.setText(d)
            self.ui.Proj_name_le.setText(Path(d).name)

    def _on_create(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not project:
            MessageDialog.warning(
                self, self.tr("警告"), self.tr("项目路径为空，请选择项目文件夹"),
            )
            return

        # 运行根目录下有应用级 SETTINGS.json，不能作为项目目录
        if self._vm.is_app_root(project):
            MessageDialog.warning(
                self, self.tr("警告"),
                self.tr("%1 是软件运行目录，不能作为项目目录，请选择其他文件夹")
                .replace("%1", project),
            )
            return

        sub = glob.glob(f"{project}\\*")
        if sub:
            MessageDialog.warning(
                self, self.tr("警告"),
                self.tr("%1 路径下存在其他文件，请重新选择空白文件夹")
                .replace("%1", project),
            )
            return

        labels = [task_display_name(name) for name in _CREATE_TASKS]
        chosen, ok = InputDialog.get_item(
            self, self.tr("检测任务"), self.tr("选择项目任务"),
            labels, 0, False,
        )
        if not ok:
            return
        try:
            task = _CREATE_TASKS[labels.index(chosen)]
        except ValueError:
            MessageDialog.warning(
                self, self.tr("警告"), self.tr("无法识别所选任务"),
            )
            return

        if self._new_project(project, task):
            self.done(1)

    def _on_open_project(self, index) -> None:
        item = self.ui.Projs_lw.item(index.row())
        if item is None:
            return
        proj = item.data(Qt.ItemDataRole.UserRole)
        if not proj:
            return

        # 失效项已被禁用，正常不会走到这里；兜底再拦一次
        if not Path(proj).exists():
            MessageDialog.warning(
                self, self.tr("无法打开"),
                self.tr("项目路径不存在：\n%1\n\n可在右键菜单中移除该记录")
                .replace("%1", proj),
            )
            return

        if not self._validate_project(proj):
            ans = MessageDialog.information(
                self, self.tr("提示"),
                self.tr("%1 不是一个完整的项目，是否将其删除？").replace("%1", proj),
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
            MessageDialog.warning(
                self, self.tr("警告"),
                self.tr("%1 路径不存在").replace("%1", project),
            )
            return
        if self._vm.is_app_root(project):
            MessageDialog.warning(
                self, self.tr("警告"),
                self.tr("%1 是软件运行目录，不是项目目录").replace("%1", project),
            )
            return
        if not self._validate_project(project):
            MessageDialog.warning(
                self, self.tr("警告"),
                self.tr("%1 不是完整的项目").replace("%1", project),
            )
            return

        # 打开成功后直接以「选中项目」退出，与双击行为一致
        if self._open_project(project):
            self.done(1)
            return
        MessageDialog.warning(
            self, self.tr("打开失败"),
            self.tr("无法打开项目：\n%1").replace("%1", project),
        )

    def _on_context_menu(self, pos) -> None:
        item = self.ui.Projs_lw.itemAt(pos)
        if item is None:
            return
        proj = item.data(Qt.ItemDataRole.UserRole)
        if not proj:
            return
        exists = Path(proj).exists()

        menu = QMenu(self)
        del_action = menu.addAction(
            self.tr("删除") if exists else self.tr("移除记录"),
        )
        action = menu.exec(self.ui.Projs_lw.mapToGlobal(pos))
        if action != del_action:
            return

        if exists:
            ans = MessageDialog.information(
                self, self.tr("提示"),
                self.tr("是否删除项目 %1？\n此操作不可恢复").replace("%1", proj),
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans != QDialogButtonBox.StandardButton.Yes:
                return
            if not self._remove_project(proj):
                MessageDialog.warning(
                    self, self.tr("删除失败"),
                    self.tr("无法删除项目：\n%1\n\n该项目可能正在使用中")
                    .replace("%1", proj),
                )
                return
        else:
            # 路径已失效，仅从应用设置中移除记录，不动磁盘
            ans = MessageDialog.information(
                self, self.tr("提示"),
                self.tr("项目路径不存在：\n%1\n\n是否仅移除该记录？")
                .replace("%1", proj),
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans != QDialogButtonBox.StandardButton.Yes:
                return
            if not self._remove_project(proj, from_disk=False):
                MessageDialog.warning(
                    self, self.tr("移除失败"),
                    self.tr("无法移除记录：\n%1").replace("%1", proj),
                )
                return

        self._populate_projects()

    def retranslate(self) -> None:
        """按当前语言刷新项目列表徽章与 tooltip。"""
        self._populate_projects()
