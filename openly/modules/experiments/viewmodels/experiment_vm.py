"""实验 ViewModel —— Qt 信号层，委托 CRUD 给 ``ExperimentModel``。

从 ``APP.Ops.experiments.ExperimentsTool`` + ``ExperimentsModel`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.modules.experiments.models.experiment_model import ExperimentModel
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.share.Pathes import PATHES


class ExperimentViewModel(Observable):
    """实验管理的 ViewModel —— 桥接 Qt 信号与纯 Model 逻辑。

    CRUD 操作委托给 ``ExperimentModel``，本类负责：
    - 增删改操作完成后发射专用信号通知 View 精确更新
    """

    # ── 专用 CRUD 信号（带变更数据） ──
    experiments_changed = Signal()              # on_project_loaded 全量刷新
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
        self._model.on_project_loaded(project_path)
        self.experiments_changed.emit()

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
        return result

    def remove_experiment(self, name: str) -> bool:
        result = self._model.remove_experiment(name)
        if result:
            self.experiment_removed.emit(name)
        return result

    def rename_experiment(self, old_name: str, new_name: str) -> bool:
        result = self._model.rename_experiment(old_name, new_name)
        if result:
            self.experiment_renamed.emit(old_name, new_name)
        return result

    def switch_experiment(self, name: str) -> bool:

        if self._model.switch_experiment(name):
            PATHES.set_experiment_dir(name)
            self.experiment_selected.emit(self._model.exp_settings)
            return True
        return False


    def copy_experiment(self, source_name: str) -> str:
        result = self._model.copy_experiment(source_name)
        if result:
            self.experiment_copied.emit(result)
        return result

    # ═══════════════════════════════════════════════════════
    # 查询
    # ═══════════════════════════════════════════════════════

    @property
    def experiment_names(self) -> list[str]:
        return self._model.experiment_names

    def save_exp_settings(self) -> None:
        """持久化当前实验设置。"""
        self._model.save_settings()
