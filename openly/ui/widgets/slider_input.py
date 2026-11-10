"""滑块 + 数字框联动复合控件。

用于参数配置中的浮点范围参数（如数据增强强度）。
内部用整数滑块按 ``10 ** decimals`` 缩放，支持极小范围（如 0~0.001）。

使用示例::

    w = SliderInput(minimum=0.0, maximum=1.0, decimals=3, step=0.01)
    w.setValue(0.5)
    w.valueChanged.connect(lambda v: print(v))
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QSizePolicy,
    QSlider,
    QWidget,
)


class SliderInput(QWidget):
    """滑块 + 数字框双向联动的浮点输入控件。

    Attributes:
        valueChanged: 用户修改值时发射，携带浮点值。
    """

    valueChanged = Signal(float)

    def __init__(
        self,
        minimum: float = 0.0,
        maximum: float = 1.0,
        decimals: int = 3,
        step: float = 0.01,
        value: float = 0.0,
        parent: QWidget | None = None,
    ) -> None:
        """初始化滑块输入控件。

        Args:
            minimum: 最小值。
            maximum: 最大值。
            decimals: 小数位数（同时决定滑块缩放精度）。
            step: 数字框步进。
            value: 初始值。
            parent: 父控件。
        """
        super().__init__(parent)

        self._decimals: int = max(0, int(decimals))
        self._scale: int = 10 ** self._decimals
        self._minimum: float = float(minimum)
        self._maximum: float = float(maximum)
        self._step: float = float(step) if step else 10 ** (-self._decimals)
        self._updating: bool = False  # 防递归标志

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setObjectName("SliderInput_hs")
        self._slider.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed,
        )
        self._slider.setFixedHeight(28)
        self._slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._spin = QDoubleSpinBox(self)
        self._spin.setObjectName("SliderInput_dsb")
        self._spin.setFixedWidth(88)
        self._spin.setFixedHeight(26)
        self._spin.setDecimals(self._decimals)
        self._spin.setKeyboardTracking(False)
        self._spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)

        layout.addWidget(self._slider, stretch=1)
        layout.addWidget(self._spin)

        self._apply_range()
        self.setValue(value)

        self._slider.valueChanged.connect(self._on_slider_changed)
        self._spin.valueChanged.connect(self._on_spin_changed)

    # ═══════════════════════════════════════════════════════
    # 公共 API
    # ═══════════════════════════════════════════════════════

    def value(self) -> float:
        """返回当前浮点值。"""
        return float(self._spin.value())

    def setValue(self, value: float) -> None:
        """程序化设置值（不发射 ``valueChanged``）。

        Args:
            value: 目标浮点值，自动钳制到 [min, max]。
        """
        v = self._clamp(float(value))
        self._updating = True
        self._spin.blockSignals(True)
        self._slider.blockSignals(True)
        self._spin.setValue(v)
        self._slider.setValue(self._to_int(v))
        self._spin.blockSignals(False)
        self._slider.blockSignals(False)
        self._updating = False

    def setRange(self, minimum: float, maximum: float) -> None:
        """设定取值范围。

        Args:
            minimum: 最小值。
            maximum: 最大值。
        """
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._apply_range()
        self.setValue(self.value())

    def setDecimals(self, decimals: int) -> None:
        """设定小数位数并重建滑块缩放。

        Args:
            decimals: 小数位数。
        """
        current = self.value()
        self._decimals = max(0, int(decimals))
        self._scale = 10 ** self._decimals
        self._spin.setDecimals(self._decimals)
        self._apply_range()
        self.setValue(current)

    def setSingleStep(self, step: float) -> None:
        """设定数字框与滑块步进。

        Args:
            step: 浮点步进。
        """
        self._step = float(step) if step else 10 ** (-self._decimals)
        self._spin.setSingleStep(self._step)
        self._slider.setSingleStep(max(1, round(self._step * self._scale)))
        self._slider.setPageStep(max(1, self._slider.singleStep() * 10))

    @property
    def spinbox(self) -> QDoubleSpinBox:
        """内部数字框，供外部安装滚轮过滤器等。"""
        return self._spin

    @property
    def slider(self) -> QSlider:
        """内部滑块。"""
        return self._slider

    # ═══════════════════════════════════════════════════════
    # 内部
    # ═══════════════════════════════════════════════════════

    def _apply_range(self) -> None:
        """根据当前 min/max/decimals/step 同步子控件范围。"""
        lo = self._to_int(self._minimum)
        hi = self._to_int(self._maximum)
        if hi < lo:
            lo, hi = hi, lo
        self._slider.setRange(lo, hi)
        self._spin.setRange(self._minimum, self._maximum)
        self._spin.setSingleStep(self._step)
        step_i = max(1, round(self._step * self._scale))
        self._slider.setSingleStep(step_i)
        self._slider.setPageStep(max(1, step_i * 10))

    def _clamp(self, value: float) -> float:
        """钳制到 [minimum, maximum]。"""
        return max(self._minimum, min(self._maximum, value))

    def _to_int(self, value: float) -> int:
        """浮点 → 滑块整数。"""
        return round(value * self._scale)

    def _from_int(self, value: int) -> float:
        """滑块整数 → 浮点。"""
        return value / self._scale

    def _emit_if_allowed(self, value: float) -> None:
        """在未被 blockSignals 且非内部更新时发射 valueChanged。"""
        if self._updating or self.signalsBlocked():
            return
        self.valueChanged.emit(value)

    def _on_slider_changed(self, int_value: int) -> None:
        """滑块拖动 → 同步数字框并发射。"""
        if self._updating:
            return
        v = self._clamp(self._from_int(int_value))
        self._updating = True
        self._spin.blockSignals(True)
        self._spin.setValue(v)
        self._spin.blockSignals(False)
        self._updating = False
        self._emit_if_allowed(v)

    def _on_spin_changed(self, float_value: float) -> None:
        """数字框编辑 → 同步滑块并发射。"""
        if self._updating:
            return
        v = self._clamp(float(float_value))
        self._updating = True
        self._slider.blockSignals(True)
        self._slider.setValue(self._to_int(v))
        self._slider.blockSignals(False)
        self._updating = False
        self._emit_if_allowed(v)
