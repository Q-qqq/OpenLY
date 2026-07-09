"""训练模块服务 —— 封装 YoloModel 训练引擎和训练配置。

对外唯一接口。外部代码只与 ``TrainingService`` 交互，不感知内部
``YoloModel`` / ``TrainingViewModel`` / ``RunViewModel`` 等细节。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.shell.contracts.project_settings import ProjectSettings
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.modules.training.models.yolo_model import YoloModel
from openly.modules.training.viewmodels.training_vm import TrainingViewModel
from openly.modules.training.viewmodels.run_vm import RunViewModel
from openly.modules.training.views.run_view import RunView


class TrainingService(QObject):
    """训练模块对外接口。

    封装 YOLO/RTDETR 模型的训练、验证、预测、导出全流程。
    外部通过 train/val/predict/export 方法触发操作。

    Signals:
        training_started: 训练已开始
        training_finished: 训练已完成
        progress_updated: 进度更新 → value, format_str
    """

    # ── 对外信号 ──
    training_started = Signal()
    training_finished = Signal()
    progress_updated = Signal(int, str)

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._proj_settings = proj_settings
        self._exp_settings = exp_settings

        # 内部组件
        self._yolo_model: YoloModel | None = None
        self._training_vm: TrainingViewModel | None = None
        self._run_vm: RunViewModel | None = None

        # 数据集引用（由外部注入）
        self._dataset_model = None

    # ── 初始化 ──

    def initialize(self, dataset_model=None) -> None:
        """初始化训练引擎。

        Args:
            dataset_model: DatasetModel 实例（可选）。
        """
        self._yolo_model = YoloModel(self._proj_settings, self._exp_settings)
        self._training_vm = TrainingViewModel(self._yolo_model)
        self._dataset_model = dataset_model

    # ── 训练操作 ──

    def train(self, **configs) -> None:
        if self._yolo_model is None:
            return
        self.training_started.emit()
        self._yolo_model.train(**configs)

    def val(self) -> None:
        if self._yolo_model:
            self._yolo_model.val()

    def predict(self, source=None) -> None:
        if self._yolo_model:
            self._yolo_model.predict(source)

    def export(self) -> None:
        if self._yolo_model:
            self._yolo_model.export()

    def collect_args(self) -> dict:
        """收集训练参数（从 TrainingViewModel 或直接返回空）。"""
        if self._training_vm:
            return {}
        return {}

    # ── View 创建 ──

    def create_run_view(self, parent=None) -> RunView:
        """创建运行日志面板。

        Returns:
            RunView 实例（可通过 .widget 获取根控件）。
        """
        view = RunView(parent)
        return view

    # ── 访问器 ──

    @property
    def yolo_model(self) -> YoloModel | None:
        return self._yolo_model

    @property
    def run_vm(self) -> RunViewModel | None:
        return self._run_vm
