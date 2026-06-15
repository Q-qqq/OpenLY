"""快速选择 ViewModel —— 阈值/抓取/漫水填充分割逻辑。

从 ``APP.Make.fastselectM.Ui_FastSelect`` 提取。

**MVVM 原则**：ViewModel 不持有任何 Qt widget 引用。
所有输入通过方法参数传入，所有输出通过 Signal 传出。
纯数据逻辑委托给 ``FastSelectModel``。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal
from ultralytics.utils import threaded

from openly.core.observable import Observable
from openly.modules.annotation.models.fastselect_model import FastSelectModel


class FastSelectViewModel(Observable):
    """快速选择的 ViewModel —— 管理阈值/抓取/漫水填充方法的选择和计算。

    **不持有 img_label 控件引用**。View 层负责读取控件状态并传入，
    以及将计算结果写回控件。
    """

    segment_computed = Signal(object)  # 计算出的 segment (list)
    finished = Signal()
    cancelled = Signal()

    def __init__(self, model: FastSelectModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model

    # ── 属性委托 ──

    @property
    def method(self) -> str:
        return self._model.method

    @method.setter
    def method(self, value: str) -> None:
        self._model.method = value
        self.notify_prop("method", value)

    @property
    def rgb_lo(self) -> int:
        return self._model.rgb_lo

    @rgb_lo.setter
    def rgb_lo(self, value: int) -> None:
        self._model.rgb_lo = value
        self.notify_prop("rgb_lo", value)

    @property
    def rgb_up(self) -> int:
        return self._model.rgb_up

    @rgb_up.setter
    def rgb_up(self, value: int) -> None:
        self._model.rgb_up = value
        self.notify_prop("rgb_up", value)

    @property
    def r_lo(self) -> int:
        return self._model.r_lo

    @r_lo.setter
    def r_lo(self, value: int) -> None:
        self._model.r_lo = value
        self.notify_prop("r_lo", value)

    @property
    def r_up(self) -> int:
        return self._model.r_up

    @r_up.setter
    def r_up(self, value: int) -> None:
        self._model.r_up = value
        self.notify_prop("r_up", value)

    @property
    def g_lo(self) -> int:
        return self._model.g_lo

    @g_lo.setter
    def g_lo(self, value: int) -> None:
        self._model.g_lo = value
        self.notify_prop("g_lo", value)

    @property
    def g_up(self) -> int:
        return self._model.g_up

    @g_up.setter
    def g_up(self, value: int) -> None:
        self._model.g_up = value
        self.notify_prop("g_up", value)

    @property
    def b_lo(self) -> int:
        return self._model.b_lo

    @b_lo.setter
    def b_lo(self, value: int) -> None:
        self._model.b_lo = value
        self.notify_prop("b_lo", value)

    @property
    def b_up(self) -> int:
        return self._model.b_up

    @b_up.setter
    def b_up(self, value: int) -> None:
        self._model.b_up = value
        self.notify_prop("b_up", value)

    # ── 分割计算（线程装饰 + Signal 发射） ──

    @threaded
    def compute(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> None:
        """根据当前方法计算分割区域。线程装饰，结果通过信号发射。

        Args:
            rect: 选择矩形 [x1, y1, x2, y2]。
            img: 原始图像（BGR）。
            levels_img: 色阶调整后的图像（可选）。
            seed: 漫水填充种子点。
        """
        obj = self._model.compute_segment(rect, img, levels_img, seed)
        self.segment_computed.emit(obj)

    # ── 提交操作描述 ──

    def build_commit_action(
        self,
        segment: np.ndarray | None,
        task: str = "detect",
        use_pencil: bool = False,
        pencil_mode: str = "add",
        cls: str = "",
    ) -> dict | None:
        """根据分割结果和上下文，返回待执行的标注操作描述。委托给 Model。"""
        return self._model.build_commit_action(segment, task, use_pencil, pencil_mode, cls)
