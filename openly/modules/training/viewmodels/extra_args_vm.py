"""额外参数 ViewModel —— 模型规模、切片、epochs/batch 配置。

从 ``APP.Make.extraargsM.Ui_ExtraArgs`` 迁移。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal
from openly.foundation.file_io import write_yaml

from openly.core.observable import Observable
from openly.core.settings import AppSettings, ExperimentSettings


class ExtraArgsViewModel(Observable):
    """额外训练参数的 ViewModel —— 模型规模选择、数据集切片、epochs/batch。"""

    args_ready = Signal(dict)  # 组装好的额外参数
    error_occurred = Signal(str)

    def __init__(
        self,
        app_settings: AppSettings,
        exp_settings: ExperimentSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.app_settings = app_settings
        self.exp_settings = exp_settings

        # 参数值
        self._epochs: int = 100
        self._batch: int = 16
        self._scale: str = "n"
        self._slice_enabled: bool = False
        self._slice_size: str = "256*256"
        self._slice_overlap: str = "0.25*0.25"
        self._slice_bg_scale: float = 0.5

    # ── 参数访问 ──

    @property
    def epochs(self) -> int:
        return self._epochs

    @epochs.setter
    def epochs(self, value: int) -> None:
        self.set_prop("epochs", value)

    @property
    def batch(self) -> int:
        return self._batch

    @batch.setter
    def batch(self, value: int) -> None:
        self.set_prop("batch", value)

    @property
    def scale(self) -> str:
        return self._scale

    @scale.setter
    def scale(self, value: str) -> None:
        self.set_prop("scale", value)

    @property
    def slice_enabled(self) -> bool:
        return self._slice_enabled

    @slice_enabled.setter
    def slice_enabled(self, value: bool) -> None:
        self.set_prop("slice_enabled", value)

    @property
    def slice_size(self) -> str:
        return self._slice_size

    @slice_size.setter
    def slice_size(self, value: str) -> None:
        self.set_prop("slice_size", value)

    @property
    def slice_overlap(self) -> str:
        return self._slice_overlap

    @slice_overlap.setter
    def slice_overlap(self, value: str) -> None:
        self.set_prop("slice_overlap", value)

    # ── 加载/保存 ──

    def load_from_experiment(self) -> None:
        """从当前实验设置加载参数。"""
        self._slice_enabled = self.exp_settings.get("slice", False)
        self._slice_size = self.exp_settings.get("slice_size", "256*256")
        self._slice_overlap = self.exp_settings.get("slice_overlap", "0.25*0.25")
        self._scale = self.exp_settings.get("scale", "n")

    def save_to_experiment(self) -> None:
        """保存切片配置到实验设置。"""
        self.exp_settings["slice"] = self._slice_enabled
        self.exp_settings["slice_size"] = self._slice_size
        self.exp_settings["slice_overlap"] = self._slice_overlap
        self.exp_settings["scale"] = self._scale

    # ── 组装参数 ──

    def build_args(self, model_yaml_path: str | None = None) -> dict[str, object]:
        """组装额外的训练参数字典。

        Args:
            model_yaml_path: 可选，模型规模 YAML 文件路径。

        Returns:
            参数字典，包含 batch, epochs, model (可选), data (可选), imgsz (可选)。
        """
        args: dict[str, object] = {
            "batch": self._batch,
            "epochs": self._epochs,
        }

        if model_yaml_path:
            args["model"] = model_yaml_path

        return args

    def get_slice_args(self) -> dict[str, object]:
        """获取切片相关的参数。"""
        return {
            "slice": self._slice_enabled,
            "slice_size": self._slice_size,
            "slice_overlap": self._slice_overlap,
        }
