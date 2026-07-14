"""训练模型基类 —— 管理路径、配置和训练生命周期信号。

不依赖 ultralytics，所有子类通过构造函数注入配置。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal


class TrainModel(QObject):
    """训练模型抽象基类。

    提供路径管理、配置存储和训练各阶段的细粒度信号。
    子类必须实现 ``train`` / ``val`` / ``predict`` / ``export``，
    并在执行过程中按阶段发射对应信号。
    """

    # ── 训练信号 ──────────────────────────────────
    training_started = Signal()
    """训练开始。"""

    training_epoch_started = Signal(int)
    """某个 epoch 开始。参数: epoch_index (从 0 开始)。"""

    training_epoch_finished = Signal(int, dict)
    """某个 epoch 完成。参数: epoch_index, metrics (含 loss/mAP 等)。"""

    training_batch_started = Signal(int, int)
    """某个 batch 开始。参数: epoch_index, batch_index。"""

    training_batch_finished = Signal(int, int, dict)
    """某个 batch 完成。参数: epoch_index, batch_index, losses (各 loss 分量)。"""

    training_finished = Signal(dict)
    """训练完成。参数: final_metrics。"""

    training_interrupted = Signal(str)
    """训练异常中断。参数: 错误信息。"""

    # ── 验证信号 ──────────────────────────────────
    val_started = Signal()
    """验证开始。"""

    val_batch_started = Signal(int)
    """某个 batch 验证开始。参数: batch_index。"""

    val_batch_finished = Signal(int, dict)
    """某个 batch 验证完成。参数: batch_index, metrics。"""

    val_finished = Signal(dict)
    """验证完成。参数: final_metrics。"""

    val_interrupted = Signal(str)
    """验证异常中断。参数: 错误信息。"""

    # ── 预测信号 ──────────────────────────────────
    predict_started = Signal()
    """预测开始。"""

    predict_image_started = Signal(str)
    """某张图像开始预测。参数: image_path。"""

    predict_image_finished = Signal(str, object)
    """某张图像预测完成。参数: image_path, result。"""

    predict_finished = Signal(object)
    """预测完成。参数: labels（所有图像的预测标签）。"""

    predict_interrupted = Signal(str)
    """预测异常中断。参数: 错误信息。"""

    # ── 导出信号 ──────────────────────────────────
    export_started = Signal()
    """导出开始。"""

    export_finished = Signal(str)
    """导出完成。参数: 导出文件路径。"""

    export_interrupted = Signal(str)
    """导出异常中断。参数: 错误信息。"""

    # ── 通用信号 ──────────────────────────────────
    progress_updated = Signal(int, str)
    """进度更新。参数: current_value, format_str（如 "3/100"）。"""

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化训练模型。

        Args:
            parent: Qt 父对象。
        """
        super().__init__(parent)

        # 内部状态
        self._proj_path: str = ""
        self._exp_name: str = ""
        self._task: str = "detect"

    # ═══════════════════════════════════════════════════════
    # 依赖注入
    # ═══════════════════════════════════════════════════════

    def set_proj(self, proj_path: str, task: str = "detect") -> None:
        """注入项目路径和任务类型，计算项目相关派生路径。

        Args:
            proj_path: 项目根目录路径。
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。
        """
        self._proj_path = proj_path
        self._task = task

    def set_exp(self, exp_name: str) -> None:
        """注入实验名称，计算实验相关派生路径。

        子类应在此方法中加载已保存的参数配置。

        Args:
            exp_name: 实验名称。
        """
        self._exp_name = exp_name
        self.load_params()

    @property
    def task(self) -> str:
        """当前任务类型。"""
        return self._task

    @property
    def params(self) -> dict[str, Any]:
        """当前参数配置字典（子类重写）。"""
        return {}

    def load_params(self) -> None:
        """加载已保存的参数配置（子类重写）。"""

    def save_params(self) -> None:
        """保存参数配置（子类重写）。"""

    def update_params(self, **kwargs) -> None:
        """更新训练参数（子类重写）。

        子类应在此方法中接收键值对参数并更新内部配置。

        Args:
            **kwargs: 要更新的参数键值对。
        """

    # ═══════════════════════════════════════════════════════
    # 路径属性
    # ═══════════════════════════════════════════════════════

    @property
    def _exp_dir(self) -> Path:
        """实验目录路径。"""
        return Path(self._proj_path) / "experiments" / self._exp_name

    def _pred_path_for(self, im_file: str | Path) -> Path:
        """预测标签输出路径。"""
        return self._exp_dir / "labels" / f"{Path(im_file).stem}.txt"

    @property
    def _dataset_dir(self) -> Path:
        """数据集目录路径。"""
        return Path(self._proj_path) / "data" / "dataset"

    @property
    def _dataset_yaml(self) -> Path:
        """数据集 yaml 路径。"""
        return self._dataset_dir / "dataset.yaml"

    @property
    def _weights_dir(self) -> Path:
        """模型权重目录路径。"""
        return self._exp_dir / "weights"

    # ═══════════════════════════════════════════════════════
    # 抽象接口（子类必须实现）
    # ═══════════════════════════════════════════════════════

    def train(self) -> None:
        """执行模型训练。"""
        raise NotImplementedError

    def val(self) -> None:
        """执行模型验证。"""
        raise NotImplementedError

    def predict(self, source=None) -> None:
        """执行模型预测。"""
        raise NotImplementedError

    def export(self) -> None:
        """导出模型。"""
        raise NotImplementedError
