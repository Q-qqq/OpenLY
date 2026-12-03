"""语言切换混入 —— 接收 LanguageChange 并刷新 UI 文案。"""

from __future__ import annotations

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QWidget

from openly.share.i18n import expand_to_fit_content


class RetranslateMixin:
    """在 ``changeEvent(LanguageChange)`` 时刷新界面文案。

    子类可实现：
    - ``retranslate()``：刷新代码里的动态 ``setText`` / 菜单标题。
    - 若有 ``self.ui.retranslateUi``，会自动调用。

    与 ``QWidget`` / ``QMainWindow`` / ``QDialog`` 一起多重继承时，
    须保证本混入的 ``changeEvent`` 被调用（放在 MRO 靠前，或子类
    ``super().changeEvent`` 能传到这里）。
    """

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        if event.type() == QEvent.Type.LanguageChange:
            self._on_language_change()
        super().changeEvent(event)  # type: ignore[misc]

    def _on_language_change(self) -> None:
        ui = getattr(self, "ui", None)
        if ui is not None and hasattr(ui, "retranslateUi"):
            ui.retranslateUi(self)
        retranslate = getattr(self, "retranslate", None)
        if callable(retranslate):
            retranslate()
        if isinstance(self, QWidget):
            expand_to_fit_content(self)
