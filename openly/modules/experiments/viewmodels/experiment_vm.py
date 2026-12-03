"""实验 ViewModel —— Qt 信号层，委托 CRUD 给 ``ExperimentModel``。

从 ``APP.Ops.experiments.ExperimentsTool`` + ``ExperimentsModel`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QObject, Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.ops.paths import increment_path
from openly.ui.framework.dialogs import MessageDialog


def _tr_action(action: str) -> str:
    """实验操作名显示文案（日志仍用中文业务键）。"""
    return {
        "切换实验": QCoreApplication.translate("Dialog", "切换实验"),
        "添加实验": QCoreApplication.translate("Dialog", "添加实验"),
        "删除实验": QCoreApplication.translate("Dialog", "删除实验"),
        "重命名实验": QCoreApplication.translate("Dialog", "重命名实验"),
        "复制实验": QCoreApplication.translate("Dialog", "复制实验"),
        "重排实验": QCoreApplication.translate("Dialog", "重排实验"),
    }.get(action, action)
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
    experiment_selected = Signal(ExperimentSettings)  # 实验切换成功（PATHES 已更新）

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = ExperimentModel()
        # 训练/验证/预测/导出进行中时锁定，避免 PATHES 被切走导致写错实验
        self._ops_locked: bool = False
        # 实验切换后各模块异步重载期间锁定，防止连点再切
        self._switch_locked: bool = False

    def set_ops_locked(self, locked: bool) -> None:
        """训练相关操作占用中时锁定实验切换。

        Args:
            locked: True 表示禁止切换/改动当前实验路径。
        """
        self._ops_locked = locked

    def begin_switch(self) -> None:
        """实验切换开始：加操作锁（由 Shell 异步重载结束后 ``end_switch``）。"""
        self._switch_locked = True

    def end_switch(self) -> None:
        """实验切换异步重载结束：解除切换锁。"""
        self._switch_locked = False

    @property
    def ops_locked(self) -> bool:
        """训练占用或实验切换重载中（此时禁止改实验）。"""
        return self._ops_locked or self._switch_locked

    def warn_ops_locked(self, action: str) -> None:
        """忙碌锁定时弹出统一提示（由 View 在回滚选中后调用）。

        Args:
            action: 用户操作描述（用于弹窗文案）。
        """
        self._ensure_ops_unlocked(action)

    def _ensure_ops_unlocked(self, action: str) -> bool:
        """忙碌锁定时提示并拒绝操作。

        Args:
            action: 用户操作描述（用于弹窗文案）。

        Returns:
            未锁定返回 True；已锁定返回 False。
        """
        if self._switch_locked:
            LOGGER.warning(f"实验切换进行中，禁止{action}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作进行中"),
                QCoreApplication.translate("Dialog", "正在切换实验，无法%1。请稍候完成后再试。")
                .replace("%1", _tr_action(action)),
            )
            return False
        if self._ops_locked:
            LOGGER.warning(f"训练相关操作进行中，禁止{action}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作进行中"),
                QCoreApplication.translate("Dialog", "当前正在训练/验证/预测/导出，无法%1。请等待完成或先停止后再试。")
                .replace("%1", _tr_action(action)),
            )
            return False
        return True

    # ═══════════════════════════════════════════════════════
    # 项目绑定
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, project_path: str, task: str) -> None:
        """绑定项目并记下任务类型，随后刷新实验列表。

        Args:
            project_path: 项目根目录路径。
            task: 项目任务类型（detect / segment / classify 等）。
        """
        try:
            self._model.on_project_loaded(project_path, task)
            self.experiments_refresh.emit()

            # 项目加载后自动选中第一个实验。
            # 不同项目的默认实验经常同名，必须强制重载，否则 PATHES 与训练曲线仍停在上一个项目。
            if self._model.experiment_names:
                self.switch_experiment(self._model.experiment_names[0], force=True)
        except Exception:
            LOGGER.exception(f"实验模块项目加载失败 project_path={project_path} task={task}")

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
        """创建实验并强制切换过去，确保 PATHES 与训练模块对齐新实验。

        新实验的训练参数由 Model 按当前项目任务写入对应任务预设，
        不复制上一个实验的参数。
        """
        if not self._ensure_ops_unlocked("添加实验"):
            return ""
        result = self._model.add_experiment(name)
        if not result:
            LOGGER.warning(f"添加实验失败 name={name}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "添加实验失败"),
                QCoreApplication.translate("Dialog", "无法创建实验 %1，可能已存在同名实验").replace("%1", name),
            )
            return ""
        # 必须 force：先更新 PATHES / 发射 experiment_selected，再刷新列表选中
        self.switch_experiment(result, force=True)
        self.experiment_added.emit(result)
        return result

    def remove_experiment(self, name: str) -> bool:
        """删除实验。

        若删除的是当前打开的实验，先切换到相邻实验再删除；
        仅剩一个实验时拒绝删除。
        """
        if not self._ensure_ops_unlocked("删除实验"):
            return False
        names = self._model.experiment_names
        if name not in names:
            LOGGER.warning(f"删除实验失败，实验不存在 name={name}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "删除实验失败"),
                QCoreApplication.translate("Dialog", "实验 %1 不存在").replace("%1", name),
            )
            return False

        if len(names) <= 1:
            LOGGER.warning(f"不能删除唯一实验 name={name}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "删除实验失败"),
                QCoreApplication.translate("Dialog", "无法删除唯一的实验"),
            )
            return False

        # 删除当前实验前先切走，避免 Model 拒绝删除，并让 shell 加载新实验
        if name == self._model.current_experiment:
            idx = names.index(name)
            fallback = names[idx + 1] if idx + 1 < len(names) else names[idx - 1]
            if not self.switch_experiment(fallback):
                return False

        result = self._model.remove_experiment(name)
        if result:
            self.experiment_removed.emit(name)
        else:
            LOGGER.warning(f"删除实验失败 name={name}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "删除实验失败"),
                QCoreApplication.translate("Dialog", "无法删除实验 %1").replace("%1", name),
            )
        return result

    def rename_experiment(self, old_name: str, new_name: str) -> bool:
        """重命名实验。若改的是当前实验，强制切换以更新 ``PATHES``。

        Model 在改名成功后已把 ``current_experiment`` 写成新名，
        必须 ``force=True``，否则 ``switch_experiment`` 会因同名直接返回，
        ``PATHES.experiment_dir`` 仍指向已不存在的旧目录，训练会写错路径。
        """
        if not self._ensure_ops_unlocked("重命名实验"):
            return False
        is_current = old_name == self._model.current_experiment
        result = self._model.rename_experiment(old_name, new_name)
        if result:
            if is_current:
                # 先切 PATHES / 重挂预测库，再通知列表刷新（与 add_experiment 同序）
                if not self.switch_experiment(new_name, force=True):
                    PATHES.set_experiment_dir(new_name)
            self.experiment_renamed.emit(old_name, new_name)
        else:
            LOGGER.warning(f"重命名实验失败 old={old_name} new={new_name}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "重命名实验失败"),
                QCoreApplication.translate("Dialog", "无法将 %1 重命名为 %2")
                .replace("%1", old_name)
                .replace("%2", new_name),
            )
        return result

    def switch_experiment(self, name: str, *, force: bool = False) -> bool:
        """切换当前实验。

        与当前实验同名且非强制时直接视为成功（不重复发信号）。
        换项目时实验名经常相同，调用方须传 ``force=True``，否则不会重载。
        训练占用或切换重载中禁止再切，避免全局 ``PATHES`` 被改写。
        成功后加切换锁并发射 ``experiment_selected``；耗时重载由 Shell
        异步完成，结束后调用 ``end_switch``。

        Args:
            name: 目标实验名称。
            force: True 时即使同名也重新加载（切换项目、重命名当前实验）。

        Returns:
            切换成功或已在目标实验上返回 True。
        """
        if not force and name == self._model.current_experiment:
            return True
        if not self._ensure_ops_unlocked("切换实验"):
            return False
        try:
            if self._model.switch_experiment(name):
                PATHES.set_experiment_dir(name)
                self.begin_switch()
                self.experiment_selected.emit(self._model.exp_settings)
                return True
            LOGGER.warning(f"切换实验失败 name={name}")
        except Exception:
            LOGGER.exception(f"切换实验失败 name={name}")
        MessageDialog.warning(
            self.parent(),
            QCoreApplication.translate("Dialog", "切换实验失败"),
            QCoreApplication.translate("Dialog", "无法切换到实验 %1，目录不存在").replace("%1", name),
        )
        return False


    def copy_experiment(self, source_name: str) -> str:
        """复制实验。

        优先使用 ``copy_{sourceName}``；若已存在则用
        ``copy_{sourceName}___{i}``（i 从 1 递增）。

        Args:
            source_name: 源实验名称。

        Returns:
            新实验名称，失败返回空字符串。
        """
        if not self._ensure_ops_unlocked("复制实验"):
            return ""
        base = PATHES.get_experiments_root() / f"copy_{source_name}"
        new_name = increment_path(base, sep="_").name

        if self._model.copy_experiment(source_name, new_name):
            self.experiment_copied.emit(new_name)
            return new_name
        LOGGER.warning(f"复制实验失败 src={source_name}")
        MessageDialog.warning(
            self.parent(),
            QCoreApplication.translate("Dialog", "复制实验失败"),
            QCoreApplication.translate("Dialog", "无法复制实验 %1").replace("%1", source_name),
        )
        return ""

    def reorder_experiments(self, names: list[str]) -> bool:
        """拖拽重排实验列表。

        Args:
            names: 拖拽后的完整名称顺序。

        Returns:
            成功返回 True。
        """
        if not self._ensure_ops_unlocked("重排实验"):
            return False
        if self._model.reorder_experiments(names):
            return True
        LOGGER.warning(f"重排实验失败 count={len(names)}")
        MessageDialog.warning(
            self.parent(),
            QCoreApplication.translate("Dialog", "重排实验失败"),
            QCoreApplication.translate("Dialog", "无法保存实验列表顺序"),
        )
        return False

    # ═══════════════════════════════════════════════════════
    # 查询
    # ═══════════════════════════════════════════════════════

    @property
    def experiment_names(self) -> list[str]:
        return self._model.experiment_names

    def save_exp_settings(self) -> None:
        """持久化当前实验设置。"""
        self._model.save_settings()
