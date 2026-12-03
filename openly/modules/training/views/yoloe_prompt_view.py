"""YOLOE 视觉示例选择对话框。

显示训练集和验证集的缩略图及真实标注，用户多选后作为视觉示例。
"""

from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QPropertyAnimation,
    QRect,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QWidget,
)

from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import InputDialog, MessageDialog
from openly.ui.widgets.thumbnail_annotations import paint_thumbnail_annotations
from openly.modules.training.viewmodels.yoloe_prompt_vm import (
    PromptImage,
    YoloePromptListModel,
    YoloePromptViewModel,
)
from openly.modules.training.views import yoloe_promptQT_ui

_DEFAULT_WIDTH = 180
_CAPTION_HEIGHT = 28
_CACHE_LIMIT = 120
_PREFETCH_BATCH = 4


class YoloePromptDelegate(QStyledItemDelegate):
    """缩略图、分片、文件名，标注叠加走界面层绘制函数。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._item_size = QSize(_DEFAULT_WIDTH, _DEFAULT_WIDTH + _CAPTION_HEIGHT)
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()

    @property
    def item_size(self) -> QSize:
        """当前列表项尺寸。"""
        return self._item_size

    def _split_label(self, split: str) -> str:
        """分片角标。字面量放在 ``tr`` 里，方便抽取英文。"""
        if split == "train":
            return self.tr("训练集")
        if split == "val":
            return self.tr("验证集")
        if split == "not_train":
            return self.tr("非训练集")
        return split

    def set_item_size(self, size: QSize) -> None:
        """更新缩略图项尺寸，并清掉按旧尺寸缓存的图。

        Args:
            size: 列表项的宽高。
        """
        if size == self._item_size:
            return
        self._item_size = QSize(size)
        self._cache.clear()

    def sizeHint(self, option, index: QModelIndex | QPersistentModelIndex) -> QSize:  # noqa: N802
        """当前缩略图项尺寸。"""
        return self._item_size

    def paint(self, painter: QPainter, option, index: QModelIndex | QPersistentModelIndex) -> None:
        """绘制一张示例图。"""
        item = index.data(Qt.ItemDataRole.UserRole)
        if not isinstance(item, PromptImage):
            return
        painter.save()
        painter.fillRect(option.rect, QColor(18, 28, 42))

        img_rect = QRect(option.rect.x() + 6, option.rect.y() + 6, option.rect.width() - 12, option.rect.height() - 28)
        pixmap = self.prepare(item, img_rect.size())
        if pixmap is not None and not pixmap.isNull():
            x = img_rect.x() + (img_rect.width() - pixmap.width()) // 2
            y = img_rect.y() + (img_rect.height() - pixmap.height()) // 2
            painter.drawPixmap(x, y, pixmap)
        if not item.has_boxes:
            painter.fillRect(img_rect, QColor(0, 0, 0, 90))

        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(0, 160, 120, 70))

        split = self._split_label(item.split)
        painter.setPen(QColor(180, 210, 230))
        split_width = min(
            option.rect.width() - 12,
            painter.fontMetrics().horizontalAdvance(split) + 8,
        )
        painter.drawText(
            QRect(option.rect.x() + 6, option.rect.y() + 6, max(split_width, 8), 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            split,
        )
        bar = QRect(option.rect.x(), option.rect.bottom() - 22, option.rect.width(), 22)
        painter.fillRect(bar, QColor(0, 90, 50, 160) if item.has_boxes else QColor(26, 72, 95, 170))
        painter.setPen(QColor(220, 255, 230) if item.has_boxes else QColor(180, 200, 210))
        name = item.filename if item.has_boxes else item.filename + self.tr("  无标注")
        painter.drawText(bar, Qt.AlignmentFlag.AlignCenter, name)
        painter.restore()

    def prepare(self, item: PromptImage, size: QSize) -> QPixmap | None:
        """取已缓存的缩略图；没有则解码、缩放并画上标注。

        Args:
            item: 示例图像。
            size: 图像在列表项里的可用区域。

        Returns:
            画好标注的缩略图。读图失败时返回 None。
        """
        key = f"{item.path}|{size.width()}x{size.height()}"
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        image = self._load_scaled(item, size)
        if image is None:
            return None
        pixmap = QPixmap.fromImage(image)
        if item.width > 0 and item.height > 0 and item.has_boxes:
            painter = QPainter(pixmap)
            paint_thumbnail_annotations(
                painter,
                item.instances,
                QRect(0, 0, pixmap.width(), pixmap.height()),
                item.width,
                item.height,
            )
            painter.end()
        self._cache[key] = pixmap
        while len(self._cache) > _CACHE_LIMIT:
            self._cache.popitem(last=False)
        return pixmap

    def is_prepared(self, item: PromptImage, size: QSize) -> bool:
        """这张图在当前显示尺寸下是否已经画进缓存。"""
        return f"{item.path}|{size.width()}x{size.height()}" in self._cache

    @staticmethod
    def _load_scaled(item: PromptImage, box: QSize) -> QImage | None:
        """按显示区域缩小后读取，避免滚动时解码整张原图。"""
        if box.width() <= 0 or box.height() <= 0:
            return None
        reader = QImageReader(item.path)
        reader.setAutoTransform(True)
        src = reader.size()
        if src.isValid() and src.width() > 0 and src.height() > 0:
            item.width = src.width()
            item.height = src.height()
            scale = min(box.width() / src.width(), box.height() / src.height())
            reader.setScaledSize(QSize(
                max(1, int(src.width() * scale)),
                max(1, int(src.height() * scale)),
            ))
        image = reader.read()
        if image.isNull():
            return None
        if item.width <= 0 or item.height <= 0:
            item.width = image.width()
            item.height = image.height()
        if image.width() > box.width() or image.height() > box.height():
            image = image.scaled(
                box,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        return image


class YoloePromptView(FramelessDialog):
    """选择用于生成 YOLOE 视觉嵌入的图像。"""

    def __init__(self, task: str, parent: QWidget | None = None) -> None:
        """加载数据集图像并显示缩略图网格。

        Args:
            task: 当前任务，决定标签按框还是多边形解析。
            parent: 父窗口。
        """
        super().__init__(parent)
        self.vm = YoloePromptViewModel(task, parent=self)
        self.ui = yoloe_promptQT_ui.Ui_YoloePrompt()
        self.ui.setupUi(self)
        self.init_ui()
        self.set_title(self.tr("YOLOE 示例设置"))

        self._list_model = YoloePromptListModel(self.vm.images, parent=self)
        self._delegate = YoloePromptDelegate(self.ui.Images_lv)
        self.ui.Images_lv.setModel(self._list_model)
        self.ui.Images_lv.setItemDelegate(self._delegate)
        self._setup_list()
        self._size_timer = QTimer(self)
        self._size_timer.setSingleShot(True)
        self._size_timer.setInterval(40)
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        bar = self.ui.Images_lv.verticalScrollBar()
        self._scroll_anim = QPropertyAnimation(bar, b"value", self)
        self._scroll_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll_anim.setDuration(180)
        self._editing_name = self.vm.active_name
        self._filling_prompts = False
        self._apply_mode_labels(self.vm.mode)
        self._connect()
        self._reload_prompt_list()
        self._select_paths(self.vm.initial_paths())
        self._on_mode_changed()
        self._prefetch_timer.start(0)

    def selected_mode(self) -> str:
        """当前选择的示例方式。返回 ``text`` 或 ``visual``，与界面译文无关。"""
        data = self.ui.Prompt_mode_cb.currentData()
        if isinstance(data, str) and data:
            return data
        return "text"

    def _apply_mode_labels(self, mode: str | None = None) -> None:
        """示例方式下拉：显示译文，数据仍为 ``text`` / ``visual``。"""
        cb = self.ui.Prompt_mode_cb
        current = mode if mode else self.selected_mode()
        cb.blockSignals(True)
        cb.setItemData(0, "text")
        cb.setItemData(1, "visual")
        cb.setItemText(0, self.tr("文本"))
        cb.setItemText(1, self.tr("视觉"))
        idx = cb.findData(current)
        cb.setCurrentIndex(idx if isinstance(idx, int) and idx >= 0 else 0)
        cb.blockSignals(False)

    def retranslate(self) -> None:
        """语言切换后刷新标题、提示和缩略图角标。"""
        self.set_title(self.tr("YOLOE 示例设置"))
        self._apply_mode_labels()
        self._refresh_hint()
        self.ui.Images_lv.viewport().update()

    def showEvent(self, event) -> None:  # noqa: N802
        """显示后再预画视口附近的缩略图，此时才有真实的列表尺寸。"""
        super().showEvent(event)
        self._schedule_prefetch()

    def selected_paths(self) -> list[str]:
        """当前选中且带标注的图像路径。"""
        selection = self.ui.Images_lv.selectionModel()
        if selection is None:
            return []
        paths: list[str] = []
        for index in selection.selectedIndexes():
            item = index.data(Qt.ItemDataRole.UserRole)
            if isinstance(item, PromptImage) and item.has_boxes:
                paths.append(item.path)
        return paths

    def _setup_list(self) -> None:
        """缩略图网格，点击切换选中。"""
        view = self.ui.Images_lv
        view.setViewMode(QListView.ViewMode.IconMode)
        view.setFlow(QListView.Flow.LeftToRight)
        view.setWrapping(True)
        view.setResizeMode(QListView.ResizeMode.Adjust)
        view.setSpacing(8)
        view.setUniformItemSizes(True)
        view.setLayoutMode(QListView.LayoutMode.Batched)
        view.setBatchSize(64)
        view.setMovement(QListView.Movement.Static)
        view.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        view.setSelectionRectVisible(True)
        view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        view.installEventFilter(self)
        view.viewport().installEventFilter(self)

    def _connect(self) -> None:
        """确定校验选择，取消关闭，滑块改尺寸，全选切换选中。"""
        self.ui.Ok_pb.clicked.connect(self._on_ok)
        self.ui.Cancel_pb.clicked.connect(self.reject)
        self.ui.Prompt_mode_cb.currentTextChanged.connect(self._on_mode_changed)
        self.ui.Thumb_size_hs.valueChanged.connect(self._on_thumb_size_changed)
        self._size_timer.timeout.connect(self._apply_thumb_size)
        self.ui.Select_all_pb.clicked.connect(self._on_select_all)
        self.ui.New_prompt_pb.clicked.connect(self._on_new_prompt)
        self.ui.Delete_prompt_pb.clicked.connect(self._on_delete_prompt)
        self.ui.Prompts_lw.currentItemChanged.connect(self._on_prompt_changed)
        selection = self.ui.Images_lv.selectionModel()
        if selection is not None:
            selection.selectionChanged.connect(self._refresh_hint)
        self.ui.Images_lv.verticalScrollBar().valueChanged.connect(self._schedule_prefetch)
        self._prefetch_timer.timeout.connect(self._prefetch_batch)

    def _on_mode_changed(self, *_args: object) -> None:
        """text 模式不要求选图；visual 模式启用选图区。"""
        visual = self.selected_mode() == "visual"
        self.ui.Images_lv.setEnabled(visual)
        self.ui.Select_all_pb.setEnabled(visual)
        self.ui.Prompts_lw.setEnabled(visual)
        self.ui.New_prompt_pb.setEnabled(visual)
        self.ui.Delete_prompt_pb.setEnabled(visual)
        self._refresh_hint()

    def _on_thumb_size_changed(self, value: int) -> None:
        """拖动时先更新数字，松手前后再重排缩略图。"""
        self.ui.Thumb_px_l.setText(f"{value} px")
        self._size_timer.start()

    def _apply_thumb_size(self) -> None:
        """按滑块值重设列表项尺寸。"""
        width = self.ui.Thumb_size_hs.value()
        self._delegate.set_item_size(QSize(width, width + _CAPTION_HEIGHT))
        view = self.ui.Images_lv
        view.setUniformItemSizes(False)
        view.setUniformItemSizes(True)
        view.doItemsLayout()
        self._schedule_prefetch()

    def eventFilter(self, watched: object, event: QEvent) -> bool:  # noqa: N802
        """把图像列表的滚轮转成按像素的缓动滚动。

        无边框基类在 ``setupUi`` 之前就会收到子控件事件，此时 ``ui`` 仍为空。
        """
        ui = getattr(self, "ui", None)
        view = getattr(ui, "Images_lv", None) if ui is not None else None
        if (
            view is not None
            and watched in (view, view.viewport())
            and event.type() == QEvent.Type.Wheel
            and isinstance(event, QWheelEvent)
        ):
            self._smooth_wheel(event)
            return True
        return super().eventFilter(watched, event)

    def _smooth_wheel(self, event: QWheelEvent) -> None:
        """滚轮一格缓动一段距离；触控板按系统给出的像素滚动。"""
        bar = self.ui.Images_lv.verticalScrollBar()
        pixel = event.pixelDelta()
        running = self._scroll_anim.state() == QPropertyAnimation.State.Running
        if not pixel.isNull():
            if running:
                self._scroll_anim.stop()
            delta = pixel.y() or pixel.x()
            bar.setValue(int(max(bar.minimum(), min(bar.maximum(), bar.value() - delta))))
            event.accept()
            return
        angle = event.angleDelta().y() or event.angleDelta().x()
        if angle == 0:
            event.accept()
            return
        current = int(self._scroll_anim.endValue()) if running else bar.value()
        if running:
            self._scroll_anim.stop()
        target = current - angle * 1.2
        target = int(max(bar.minimum(), min(bar.maximum(), target)))
        self._scroll_anim.setStartValue(bar.value())
        self._scroll_anim.setEndValue(target)
        self._scroll_anim.start()
        event.accept()

    def _schedule_prefetch(self, *_args: object) -> None:
        """滚动或改尺寸后，空闲时预画即将进入视口的缩略图。"""
        self._prefetch_timer.start(0)

    def _prefetch_batch(self) -> None:
        """每轮只解码几张，避免一次卡住滚动。"""
        view = self.ui.Images_lv
        if self._list_model.rowCount() == 0:
            return
        spacing = view.spacing()
        item = self._delegate.item_size
        stride_x = max(1, item.width() + spacing)
        viewport = view.viewport()
        cols = max(1, (viewport.width() + spacing) // stride_x)
        first = view.indexAt(QPoint(spacing, spacing))
        last = view.indexAt(QPoint(max(0, viewport.width() - 2), max(0, viewport.height() - 2)))
        if not first.isValid():
            return
        start = max(0, first.row() - cols * 2)
        end = last.row() if last.isValid() else first.row()
        end = min(self._list_model.rowCount() - 1, max(end, first.row()) + cols * 2)
        slot = QSize(max(1, item.width() - 12), max(1, item.height() - 28))
        prepared = 0
        for row in range(start, end + 1):
            image = self._list_model.index(row, 0).data(Qt.ItemDataRole.UserRole)
            if not isinstance(image, PromptImage):
                continue
            if self._delegate.is_prepared(image, slot):
                continue
            self._delegate.prepare(image, slot)
            prepared += 1
            if prepared >= _PREFETCH_BATCH:
                self._prefetch_timer.start(0)
                return

    def _on_select_all(self) -> None:
        """选中全部带标注的图像；已经全选时改为清空。"""
        selection = self.ui.Images_lv.selectionModel()
        if selection is None:
            return
        if self.vm.annotated_count == 0:
            MessageDialog.warning(
                self, self.tr("无法全选"), self.tr("当前没有带标注的图像"),
            )
            return
        if len(self.selected_paths()) == self.vm.annotated_count:
            selection.clearSelection()
            return
        self._select_paths([
            image.path for image in self.vm.images if image.has_boxes
        ])

    def _select_paths(self, paths: list[str]) -> None:
        """按路径勾选图像。不在列表里的路径会被忽略。"""
        selection = self.ui.Images_lv.selectionModel()
        if selection is None:
            return
        wanted = set(paths)
        chosen = QItemSelection()
        for row in range(self._list_model.rowCount()):
            index = self._list_model.index(row, 0)
            item = index.data(Qt.ItemDataRole.UserRole)
            if isinstance(item, PromptImage) and item.has_boxes and item.path in wanted:
                chosen.select(index, index)
        selection.select(chosen, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _reload_prompt_list(self) -> None:
        """按提示库刷新左侧列表，并保持当前正在编辑的项。"""
        self._filling_prompts = True
        listing = self.ui.Prompts_lw
        listing.clear()
        for prompt in self.vm.prompts:
            listing.addItem(prompt.name)
        if self._editing_name:
            matches = listing.findItems(self._editing_name, Qt.MatchFlag.MatchExactly)
            if matches:
                listing.setCurrentItem(matches[0])
        self._filling_prompts = False

    def _current_prompt_name(self) -> str:
        """左侧当前选中的提示名。"""
        item = self.ui.Prompts_lw.currentItem()
        return item.text() if item is not None else ""

    def _on_prompt_changed(self, *_args: object) -> None:
        """点一条已保存的提示时，用它的图像替换当前勾选。"""
        if self._filling_prompts:
            return
        name = self._current_prompt_name()
        if not name:
            return
        self._editing_name = name
        self._select_paths(self.vm.paths_of(name))

    def _on_new_prompt(self) -> None:
        """用当前勾选新建一条提示。"""
        if not self.selected_paths():
            MessageDialog.warning(
                self, self.tr("无法新建提示"), self.tr("请至少选择一张带标注的图像"),
            )
            return
        text, ok = InputDialog.get_text(self, self.tr("新建提示"), self.tr("提示名称"))
        if not ok:
            return
        reason = self.vm.create_prompt(text, self.selected_paths())
        if reason:
            MessageDialog.warning(self, self.tr("无法新建提示"), reason)
            return
        self._editing_name = text.strip()
        self._reload_prompt_list()

    def _on_delete_prompt(self) -> None:
        """删除左侧选中的提示。图像勾选保持不动。"""
        name = self._current_prompt_name()
        if not name:
            MessageDialog.warning(
                self, self.tr("无法删除提示"), self.tr("请先选择要删除的提示"),
            )
            return
        reason = self.vm.delete_prompt(name)
        if reason:
            MessageDialog.warning(self, self.tr("无法删除提示"), reason)
            return
        if self._editing_name == name:
            self._editing_name = ""
        self._reload_prompt_list()

    def _refresh_hint(self, *_args: object) -> None:
        """同步提示文字和全选按钮。"""
        selected = len(self.selected_paths())
        mode = self.selected_mode()
        if mode == "text":
            self.ui.Hint_l.setText(
                self.tr("文本示例：用数据集类别名生成文本嵌入。切换为「视觉」后可勾选带标注的图像。")
            )
        else:
            self.ui.Hint_l.setText(
                self.tr(
                    "共 %1 张，其中 %2 张有标注，已选 %3 张。点击图像选择视觉示例，没有标注的图像不能选。"
                )
                .replace("%1", str(len(self.vm.images)))
                .replace("%2", str(self.vm.annotated_count))
                .replace("%3", str(selected))
            )
        all_selected = self.vm.annotated_count > 0 and selected == self.vm.annotated_count
        self.ui.Select_all_pb.setText(
            self.tr("取消全选") if all_selected else self.tr("全选")
        )

    def _on_ok(self) -> None:
        """记住示例方式与勾选；visual 至少一张带标注的图。"""
        mode = self.selected_mode()
        paths = self.selected_paths()
        if mode == "visual" and not paths:
            MessageDialog.warning(
                self, self.tr("无法生成示例"), self.tr("请至少选择一张带标注的图像"),
            )
            return
        reason = self.vm.commit_selection(self._editing_name, paths, mode=mode)
        if reason:
            MessageDialog.warning(self, self.tr("无法生成示例"), reason)
            return
        self.accept()
