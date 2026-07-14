"""实验 ViewModel —— Qt 信号层，委托 CRUD 给 ``ExperimentModel``。

从 ``APP.Ops.experiments.ExperimentsTool`` + ``ExperimentsModel`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ultralytics_old.utils import LOGGER

from openly.core.observable import Observable
from openly.modules.experiments.models.experiment_model import ExperimentModel
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings


class ExperimentViewModel(Observable):
    """实验管理的 ViewModel —— 桥接 Qt 信号与纯 Model 逻辑。

    CRUD 操作委托给 ``ExperimentModel``，本类负责：
    - 训练保护（通过 ``ultralytics.utils.LOGGER.training`` 检测训练状态）
    - 增删改操作完成后发射专用信号通知 View 精确更新
    """

    # ── 专用 CRUD 信号（带变更数据） ──
    experiments_changed = Signal()              # init_project 全量刷新
    experiment_added = Signal(str)             # name
    experiment_removed = Signal(str)           # name
    experiment_renamed = Signal(str, str)      # old_name, new_name
    experiment_copied = Signal(str)            # new_name

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = ExperimentModel()

    # ═══════════════════════════════════════════════════════
    # 项目绑定
    # ═══════════════════════════════════════════════════════

    def init_project(self, project_path: str) -> None:
        self._model.init_project(project_path)
        self.experiments_changed.emit()

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def project_path(self) -> str:
        return self._model.project_path

    @property
    def exp_settings(self) -> ExperimentSettings:
        return self._model.exp_settings

    @property
    def current_experiment(self) -> str:
        return self._model.current_experiment

    @current_experiment.setter
    def current_experiment(self, name: str) -> None:
        self._model.current_experiment = name

    @property
    def is_training(self) -> bool:
        return LOGGER.training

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
        if self.is_training:
            raise RuntimeError("训练正在进行中，无法切换实验！")
        return self._model.switch_experiment(name)

    def copy_experiment(self, source_name: str) -> str:
        result = self._model.copy_experiment(source_name)
        if result:
            self.experiment_copied.emit(result)
        return result

    def load_settings(self, name: str) -> None:
        """加载实验设置（供 Service 调用）。

        Args:
            name: 实验名称。
        """
        self._model.load_settings(name)

    # ═══════════════════════════════════════════════════════
    # 查询
    # ═══════════════════════════════════════════════════════

    @property
    def experiment_names(self) -> list[str]:
        return self._model.experiment_names

    def get_description(self, name: str) -> str:
        return self._model.get_description(name)

    def set_description(self, name: str, description: str) -> None:
        self._model.set_description(name, description)
        self.notify_prop("description", description)
