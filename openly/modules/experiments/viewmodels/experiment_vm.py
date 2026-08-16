"""实验 ViewModel —— Qt 信号层，委托 CRUD 给 ``ExperimentModel``。

从 ``APP.Ops.experiments.ExperimentsTool`` + ``ExperimentsModel`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.ops.paths import increment_path
from openly.ui.framework.dialogs import MessageDialog
from openly.modules.experiments.models.experiment_model import ExperimentModel
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.share.Pathes import PATHES


class ExperimentViewModel(Observable):
    """实验管理的 ViewModel —— 桥接 Qt 信号与纯 Model 逻辑。

    CRUD 操作委托给 ``ExperimentModel``，本类负责：
    - 增删改操作完成后发射专用信号通知 View 精确更新
    """

    # ── 专用 CRUD 信号（带变更数据） ──
    experiments_refresh = Signal()              # on_project_loaded 全量刷新
    experiment_added = Signal(str)             # name
    experiment_removed = Signal(str)           # name
    experiment_renamed = Signal(str, str)      # old_name, new_name
    experiment_copied = Signal(str)            # new_name
    experiment_selected = Signal(ExperimentSettings)  # 实验切换成功

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = ExperimentModel()

    # ═══════════════════════════════════════════════════════
    # 项目绑定
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, project_path: str) -> None:
        try:
            self._model.on_project_loaded(project_path)
            self.experiments_refresh.emit()

            # 项目加载后自动选中第一个实验
            if self._model.experiment_names:
                self.switch_experiment(self._model.experiment_names[0])
        except Exception:
            LOGGER.exception(f"实验模块项目加载失败 project_path={project_path}")

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def exp_settings(self) -> ExperimentSettings:
        return self._model.exp_settings

    @property
    def current_experiment(self) -> str:
        return self._model.current_experiment

    @current_experiment.setter
    def current_experiment(self, name: str) -> None:
        self._model.current_experiment = name

    # ═══════════════════════════════════════════════════════
    # CRUD
    # ═══════════════════════════════════════════════════════

    def add_experiment(self, name: str = "") -> str:
        result = self._model.add_experiment(name)
        if result:
            self.experiment_added.emit(result)
        else:
            LOGGER.warning(f"添加实验失败 name={name}")
            MessageDialog.warning(self.parent(), "添加实验失败", f"无法创建实验 {name}，可能已存在同名实验")
        return result

    def remove_experiment(self, name: str) -> bool:
        result = self._model.remove_experiment(name)
        if result:
            self.experiment_removed.emit(name)
        else:
            LOGGER.warning(f"删除实验失败 name={name}")
            MessageDialog.warning(self.parent(), "删除实验失败", f"无法删除实验 {name}，可能是当前打开的实验")
        return result

    def rename_experiment(self, old_name: str, new_name: str) -> bool:
        result = self._model.rename_experiment(old_name, new_name)
        if result:
            self.experiment_renamed.emit(old_name, new_name)
        else:
            LOGGER.warning(f"重命名实验失败 old={old_name} new={new_name}")
            MessageDialog.warning(self.parent(), "重命名实验失败", f"无法将 {old_name} 重命名为 {new_name}")
        return result

    def switch_experiment(self, name: str) -> bool:

        if self._model.switch_experiment(name):
            PATHES.set_experiment_dir(name)
            self.experiment_selected.emit(self._model.exp_settings)
            return True
        LOGGER.warning(f"切换实验失败 name={name}")
        MessageDialog.warning(self.parent(), "切换实验失败", f"无法切换到实验 {name}，目录不存在")
        return False


    def copy_experiment(self, source_name: str) -> str:
        """复制实验，通过 ``increment_path`` 获取新的实验路径。

        Args:
            source_name: 源实验名称。

        Returns:
            新实验名称，失败返回空字符串。
        """
        base = PATHES.get_experiments_root() / f"copy_{source_name}"
        new_name = increment_path(base, sep="_").name

        if self._model.copy_experiment(source_name, new_name):
            self.experiment_copied.emit(new_name)
            return new_name
        LOGGER.warning(f"复制实验失败 src={source_name}")
        MessageDialog.warning(self.parent(), "复制实验失败", f"无法复制实验 {source_name}")
        return ""

    # ═══════════════════════════════════════════════════════
    # 查询
    # ═══════════════════════════════════════════════════════

    @property
    def experiment_names(self) -> list[str]:
        return self._model.experiment_names

    def save_exp_settings(self) -> None:
        """持久化当前实验设置。"""
        self._model.save_settings()
