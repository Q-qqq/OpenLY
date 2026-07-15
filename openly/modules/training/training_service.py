"""训练模块服务 —— 封装 YoloModel 训练引擎和训练配置。

对外唯一接口。外部代码只与 ``TrainingService`` 交互，不感知内部
``YoloModel`` / ``TrainingViewModel`` / ``RunViewModel`` 等细节。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.shell.contracts.project_settings import ProjectSettings
from openly.share import logger
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema
from openly.modules.training.models import YoloModel
from openly.modules.training.viewmodels.training_vm import TrainingViewModel
from openly.modules.training.viewmodels.run_vm import RunViewModel
from openly.modules.training.views.run_view import RunView
from openly.modules.training.views.train_view import TrainView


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
        self._training_vm: TrainingViewModel | None = None
        self._run_vm: RunViewModel | None = None
        self._train_view: TrainView | None = None

        # 数据集引用（由外部注入）
        self._dataset_model = None

    # ── 初始化 ──

    def initialize(self, dataset_model=None, task: str = "detect") -> None:
        """初始化训练引擎。

        TrainingViewModel 在 ``set_project`` 中根据 task 自动创建 YoloModel。

        Args:
            dataset_model: DatasetModel 实例（可选）。
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。
        """
        self._training_vm = TrainingViewModel(parent=self)
        self._training_vm.set_project(self._proj_settings.name, task)
        self._training_vm.set_experiment(self._exp_settings.name)
        self._training_vm.connect_model()
        self._dataset_model = dataset_model

    # ── 训练操作 ──

    def train(self) -> None:
        model = self._training_vm.model if self._training_vm else None
        if model is None:
            logger.warning("训练模型未初始化，跳过 train()")
            return
        logger.info("开始训练，任务=%s，项目=%s", self._proj_settings.task, self._proj_settings.name)
        self.training_started.emit()
        model.train()

    def val(self) -> None:
        model = self._training_vm.model if self._training_vm else None
        if model:
            model.val()

    def predict(self, source=None) -> None:
        model = self._training_vm.model if self._training_vm else None
        if model:
            model.predict(source)

    def export(self) -> None:
        model = self._training_vm.model if self._training_vm else None
        if model:
            model.export()

    def collect_params(self) -> YOLOParamSchema:
        """收集训练参数值。

        Returns:
            携带当前参数值的 YOLOParamSchema 实例。
        """
        return YOLOParamSchema()

    # ── View 创建 ──

    def create_run_view(self, parent=None) -> RunView:
        """创建运行日志面板。

        Returns:
            RunView 实例（可通过 .widget 获取根控件）。
        """
        view = RunView(parent)
        return view

    def create_train_view(self, parent=None) -> TrainView:
        """创建指标面板并连接训练信号。

        Returns:
            TrainView 实例（QWidget，可直接嵌入 shell 布局）。
        """
        if self._training_vm is None:
            self._training_vm = TrainingViewModel(parent=parent)
            self._training_vm.set_project(self._proj_settings.name)
            self._training_vm.set_experiment(self._exp_settings.name)
        self._train_view = TrainView(self._training_vm, parent)
        self._wire_metrics()
        return self._train_view

    # ── Metrics 信号接线 ──

    def _wire_metrics(self) -> None:
        """委托 ViewModel 自行连接 TrainModel 信号。"""
        if self._training_vm is not None:
            self._training_vm.connect_model()

    # ── 访问器 ──

    @property
    def yolo_model(self) -> YoloModel | None:
        return self._training_vm.model if self._training_vm else None

    @property
    def run_vm(self) -> RunViewModel | None:
        return self._run_vm

    @property
    def train_view(self) -> TrainView | None:
        return self._train_view

    @property
    def training_vm(self) -> TrainingViewModel | None:
        return self._training_vm
