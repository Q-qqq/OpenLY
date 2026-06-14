"""图像筛选 View —— 筛选面板的薄包装。

MVVM 原则：View 拥有自己的控件树，不接收外部传入的裸控件。
通过 ``.widget`` 属性暴露根控件供 shell 嵌入主窗口布局。
所有对外通信通过 ViewModel Signal 完成。
"""

from __future__ import annotations

from PySide6.QtCore import QObject
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QPushButton, QLineEdit, QListView, QLabel,
)


class SiftView(QObject):
    """图像筛选视图 —— 自包含控件树。

    不再接收 13 个外部控件引用，改为自行创建并管理控件树。
    """

    def __init__(
        self,
        view_model,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model

        # ── 创建自有控件树 ──
        self._widget = QWidget()
        root = QVBoxLayout(self._widget)
        root.setContentsMargins(0, 0, 0, 0)

        # 状态标签
        self._status_label = QLabel("就绪")
        root.addWidget(self._status_label)

        # 筛选条件表单
        form = QFormLayout()

        self._class_cbb = QComboBox()
        self._class_cbb.addItem("全部类别", "")
        self._class_cbb.setEditable(False)
        form.addRow("类别:", self._class_cbb)

        self._date_cbb = QComboBox()
        self._date_cbb.addItem("全部日期", "")
        self._date_pb = QPushButton("选择日期")
        date_row = QHBoxLayout()
        date_row.addWidget(self._date_cbb)
        date_row.addWidget(self._date_pb)
        form.addRow("日期:", date_row)

        self._dataset_cbb = QComboBox()
        self._dataset_cbb.addItems(["all", "train", "val", "no_label"])
        form.addRow("数据集:", self._dataset_cbb)

        self._tags_cbb = QComboBox()
        self._tags_cbb.addItem("全部标签", "")
        self._tags_cbb.setEditable(False)
        form.addRow("标签:", self._tags_cbb)

        self._confusion_cbb = QComboBox()
        self._confusion_cbb.addItem("全部", "")
        form.addRow("混淆:", self._confusion_cbb)

        root.addLayout(form)

        # 搜索行
        search_row = QHBoxLayout()
        self._search_le = QLineEdit()
        self._search_le.setPlaceholderText("搜索图像名称...")
        self._update_pb = QPushButton("刷新")
        self._reset_pb = QPushButton("重置")
        search_row.addWidget(self._search_le)
        search_row.addWidget(self._update_pb)
        search_row.addWidget(self._reset_pb)
        root.addLayout(search_row)

        # 批量操作行
        batch_row = QHBoxLayout()
        self._ops_cbb = QComboBox()
        self._ops_cbb.addItems(["批量操作", "设为train", "设为val", "设为no_label"])
        self._batch_ops_pb = QPushButton("执行")
        self._select_all_pb = QPushButton("全选")
        batch_row.addWidget(self._ops_cbb)
        batch_row.addWidget(self._batch_ops_pb)
        batch_row.addWidget(self._select_all_pb)
        root.addLayout(batch_row)

        # 图像列表
        self._images_lv = QListView()
        root.addWidget(self._images_lv)

        self._connect()

    @property
    def widget(self) -> QWidget:
        """返回根控件，供 shell 嵌入主窗口布局。"""
        return self._widget

    def _connect(self) -> None:
        """内部信号连接（View 控件 → ViewModel）。"""
        self._class_cbb.currentTextChanged.connect(self.vm.set_class_filter)
        self._dataset_cbb.currentTextChanged.connect(self.vm.set_dataset_filter)
        self._tags_cbb.currentTextChanged.connect(self.vm.set_tag_filter)
        self._search_le.textChanged.connect(self.vm.set_search)
        self._select_all_pb.clicked.connect(self.vm.select_all)
        self._update_pb.clicked.connect(lambda: self.vm._apply_filters())
        self._reset_pb.clicked.connect(self._on_reset)

        # ViewModel → View
        self.vm.filter_changed.connect(self._on_filter_changed)

    def _on_filter_changed(self, results: list) -> None:
        count = len(results) if results else 0
        self._status_label.setText(f"筛选结果: {count} 张图像")

    def _on_reset(self) -> None:
        """重置所有筛选条件。"""
        self.vm._selected_class = ""
        self.vm._selected_date = ""
        self.vm._selected_tags = ""
        self.vm._selected_dataset = "all"
        self.vm._search_text = ""
        self.vm._apply_filters()

    # ── 公开控件访问器（供 shell 动态填充选项） ──

    def set_class_options(self, names: list[str]) -> None:
        """设置类别下拉选项。"""
        self._class_cbb.clear()
        self._class_cbb.addItem("全部类别", "")
        for n in names:
            self._class_cbb.addItem(n, n)

    def set_tag_options(self, tags: list[str]) -> None:
        """设置标签下拉选项。"""
        self._tags_cbb.clear()
        self._tags_cbb.addItem("全部标签", "")
        for t in tags:
            self._tags_cbb.addItem(t, t)

    def set_confusion_options(self, names: list[str]) -> None:
        """设置混淆矩阵下拉选项。"""
        self._confusion_cbb.clear()
        self._confusion_cbb.addItem("全部", "")
        for n in names:
            self._confusion_cbb.addItem(n, n)
