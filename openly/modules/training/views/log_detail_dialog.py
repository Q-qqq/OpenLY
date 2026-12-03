"""日志详情窗口 —— 独立弹窗显示全部日志内容。

双击训练面板日志区域时弹出，继承 ``FramelessDialog``，
提供完整宽度、原生滚动条、文本可选可复制的大窗口查看体验。
新增日志实时同步到此窗口。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from openly.ui.framework.base_dialog import FramelessDialog


class LogDetailDialog(FramelessDialog):
    """日志详情独立弹窗。

    继承 ``FramelessDialog`` 获得无边框窗口 + 边缘调整大小能力。
    使用 QTextEdit + HTML 渲染各级别日志颜色，
    暗色背景匹配终端风格，支持文本选择和复制。
    监听 ``TrainLogWidget.log_appended`` 信号，新日志实时追加。
    """

    # ── 级别 → HTML 颜色映射 ──
    LEVEL_COLORS: dict[str, str] = {
        "INFO": "#00f3e6",
        "WARNING": "#ffa500",
        "ERROR": "#ff355e",
        "CRITICAL": "#ff355e",
        "METRIC": "#00ff9d",
        "PROGRESS": "#00ff9d",
        "DEBUG": "#888888",
    }

    def __init__(
        self,
        log_widget: QWidget,
        parent: QWidget | None = None,
    ) -> None:
        """初始化日志详情窗口。

        构建纯代码 UI 对象以满足 ``FramelessDialog`` 接口要求，
        包括标题栏（Logo + 标题 + 关闭按钮）和日志文本区域。

        Args:
            log_widget: 源 ``TrainLogWidget`` 实例，用于读取历史行和接收新日志。
            parent: 父窗口。
        """
        super().__init__(parent)
        self._log_widget = log_widget

        # ── 构建纯代码 UI 对象（FramelessDialog 要求 self.ui 存在） ──
        self.ui = _LogDetailUI(self)
        self.init_ui()
        self.set_title(self.tr("训练日志详情"))

        self.resize(800, 550)
        self.setMinimumSize(500, 300)

        # ── 连接实时日志信号 ──
        log_widget.log_appended.connect(self._on_log_appended)
        log_widget.log_replaced.connect(self._on_log_replaced)

        # ── 初始加载全部历史日志 ──
        self._populate(list(log_widget._lines))

    def retranslate(self) -> None:
        """语言切换后刷新标题。"""
        self.set_title(self.tr("训练日志详情"))

    def _populate(self, lines: list[tuple[str, str, str]]) -> None:
        """将日志条目渲染为 HTML 并写入 QTextEdit。

        Args:
            lines: 日志条目列表，每项为 ``(timestamp, level, message)``。
        """
        html_parts = [
            '<html><body style="font-size:10pt; line-height:1.4; white-space:pre-wrap;">',
        ]
        for _ts, level, msg in lines:
            color = self.LEVEL_COLORS.get(level, "#c8ccd4")
            safe_msg = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            html_parts.append(
                f'<span style="color:{color};white-space:pre-wrap;">{safe_msg}</span><br>',
            )
        html_parts.append("</body></html>")
        self.ui.log_text_edit.setHtml("".join(html_parts))

    def _on_log_appended(self, _ts: str, level: str, msg: str) -> None:
        """新日志条目 → 实时追加到 QTextEdit 末尾并自动滚动。

        Args:
            _ts: 时间戳（HH:MM:SS），控件不再显示，保留以匹配信号签名。
            level: 日志级别。
            msg: 消息文本。
        """
        color = self.LEVEL_COLORS.get(level, "#c8ccd4")
        safe_msg = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        html = f'<span style="color:{color};white-space:pre-wrap;">{safe_msg}</span><br>'

        te = self.ui.log_text_edit
        cursor = te.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertHtml(html)
        # 自动滚动到底部
        scrollbar = te.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_log_replaced(self, _ts: str, _level: str, _msg: str) -> None:
        """进度行就地更新 → 按控件里的全文重绘，避免末行对不齐。"""
        self._populate(list(self._log_widget._lines))
        te = self.ui.log_text_edit
        scrollbar = te.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


class _LogDetailUI:
    """LogDetailDialog 的纯代码 UI 构建器。

    提供 ``FramelessDialog`` 接口要求的标题栏控件
    （Dialog_head_f / Dialog_logo_l / Dialog_title_l / Close_pb）
    以及自定义的日志文本区域 log_text_edit。

    不使用行内 ``setStyleSheet()``，所有样式由主题 QSS 统一控制。
    控件通过 objectName 匹配 technology.qss 中的选择器。
    """

    def __init__(self, dialog: LogDetailDialog) -> None:
        """构建完整的窗口控件树。

        Args:
            dialog: 宿主 ``LogDetailDialog`` 实例。
        """
        # ── 主布局 ──
        main_layout = QVBoxLayout(dialog)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(2, 2, 2, 2)

        # ── 标题栏 QFrame（FramelessDialog 通过 objectName 查找用于拖动） ──
        self.Dialog_head_f = QFrame(dialog)
        self.Dialog_head_f.setObjectName("Dialog_head_f")
        self.Dialog_head_f.setMinimumHeight(35)
        self.Dialog_head_f.setMaximumHeight(35)

        header_layout = QHBoxLayout(self.Dialog_head_f)
        header_layout.setSpacing(6)
        header_layout.setContentsMargins(8, 4, 4, 4)

        # Logo（objectName 匹配 theme 中 QLabel[objectName^="Dialog_logo_"]）
        self.Dialog_logo_l = QLabel(self.Dialog_head_f)
        self.Dialog_logo_l.setObjectName("Dialog_logo_l")
        header_layout.addWidget(self.Dialog_logo_l)

        # 标题文字（objectName 匹配 theme 中 QLabel[objectName^="Dialog_title_"]）
        self.Dialog_title_l = QLabel("训练日志详情", self.Dialog_head_f)
        self.Dialog_title_l.setObjectName("Dialog_title_l")
        header_layout.addWidget(self.Dialog_title_l, 1)

        # 关闭按钮（FramelessDialog._init_menu 自动连接 clicked → on_exit）
        self.Close_pb = QPushButton("X", self.Dialog_head_f)
        self.Close_pb.setObjectName("Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))
        self.Close_pb.setAutoDefault(False)
        self.Close_pb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        header_layout.addWidget(self.Close_pb)

        main_layout.addWidget(self.Dialog_head_f)

        # ═══════════════════════════════════════
        # 日志文本区域（objectName 匹配 theme 中 QTextEdit 选择器）
        # ═══════════════════════════════════════
        self.log_text_edit = QTextEdit(dialog)
        self.log_text_edit.setObjectName("log_text_edit")
        self.log_text_edit.setReadOnly(True)
        self.log_text_edit.setFont(QFont("Consolas", 10))  # 等宽字体，QSS 主题不会覆盖
        main_layout.addWidget(self.log_text_edit, 1)
