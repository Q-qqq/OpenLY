"""图像列表委托 —— 原图缩放缓存 + 自定义绘制。

负责 QListView 每个列表项的视觉呈现和图像缓存管理。
遵循 MVVM 原则：图像加载和缓存属于 View 层关注的内容。

不再读取预生成的缩略图，改为从 ``ImageInfo.full_path`` 加载原图
并缩放至列表项显示尺寸后缓存。

从 ``openly.modules.datasets.models.image_list_model`` 拆分，
图像加载逻辑从 ``ImageListModel`` 移入此类。
"""

from __future__ import annotations

import copy

from PySide6.QtCore import (
    Qt, QRect, QSize, QModelIndex, QPersistentModelIndex,
)
from PySide6.QtGui import QPainter, QPixmap, QImage, QColor
from PySide6.QtWidgets import QStyledItemDelegate, QStyle

from openly.modules.annotation.contracts.draw_utils import (
    draw_bboxes, draw_classify, draw_keypoints, draw_obbs, draw_segments,
)
from openly.modules.datasets.models.lru_cache import LRUCache
from openly.modules.datasets.viewmodels.image_list_vm import ImageListModel
from openly.share import LOGGER
from openly.ui.widgets.geometry import generate_distinct_colors

# ═══════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════

_RESOURCE_ERROR_PNG = ".\\resources\\images\\error.png"
_RESOURCE_HOLDER_PNG = ".\\resources\\images\\holder.png"
_RESOURCE_BG_PNG = ".\\resources\\images\\background.png"

DEFAULT_CACHE_SIZE = 500


class ImageListDelegate(QStyledItemDelegate):
    """自定义图像列表项绘制委托 —— 管理图像缓存和视觉呈现。

    负责每个列表项的视觉呈现：
    - 背景纹理（background.png）。
    - 原图缩放后居中绘制。
    - 标注状态标识（已标注项左上角绿色圆点 + "已标注" 文字）。
    - 文件名叠加层（底部半透明背景 + 文字，已标注用绿色系，未标注用蓝色系）。
    - 选中/悬停状态的高亮蒙层。

    图像通过 LRU 内存缓存管理：
    - 原图路径 → 缩放后的 QPixmap。
    - 容量上限 DEFAULT_CACHE_SIZE，自动淘汰最久未使用的条目。
    - 列表项尺寸变化时自动清空缓存，以新尺寸重新缩放。

    Attributes:
        hover_row: 当前鼠标悬停的行号（-1 表示无悬停）。
        background: 列表项背景纹理图。
    """

    def __init__(self, parent=None) -> None:
        """初始化绘制委托。

        Args:
            parent: Qt 父对象（通常是 QListView）。
        """
        super().__init__(parent)
        self.hover_row = -1
        self._item_size = QSize(190, 205)  # 默认尺寸，后续根据视口高度自适应

        # ── 图像缓存 ──
        self._image_cache = LRUCache(DEFAULT_CACHE_SIZE)

        # ── 占位图 ──
        self._image_holder = QPixmap(_RESOURCE_HOLDER_PNG)
        self._image_error = QPixmap(_RESOURCE_ERROR_PNG)
        self.background = QPixmap(_RESOURCE_BG_PNG)

        # ── 标注绘制 ──
        self._annotation_colors: dict[int, list[list[int]]] = {}  # n_classes → [[R,G,B], ...]
        self._show_annotations: bool = True

    # ═══════════════════════════════════════════════════════
    # 图像加载（从原图缩放）
    # ═══════════════════════════════════════════════════════

    def _get_scaled_image(self, image_path: str) -> QPixmap:
        """获取缩放后的图像（先查 LRU 内存缓存，未命中则从原图加载并缩放）。

        加载原图后缩放至列表项显示区域尺寸再缓存，
        避免缓存全分辨率原图导致内存占用过高。

        Args:
            image_path: 原图绝对路径（来自 ImageInfo.full_path）。

        Returns:
            缩放后的 QPixmap，失败时返回错误占位图。
        """
        if not image_path:
            return self._image_holder

        cached = self._image_cache.get(image_path)
        if cached and not cached.isNull():
            return cached

        try:
            img = QImage(image_path)
            if img.isNull():
                raise ValueError("Failed to load image")

            # 缩放至列表项显示区域尺寸（扣除底部文件名条 25px）
            show_h = max(1, self._item_size.height() - 25)
            show_w = max(1, self._item_size.width() - 10)
            scaled = img.scaled(
                show_w, show_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            pixmap = QPixmap.fromImage(scaled)
            if pixmap.isNull():
                raise ValueError("Failed to convert")
            self._image_cache.put(image_path, pixmap)
            return pixmap
        except Exception:
            LOGGER.exception(f"加载可视化图像失败 path={image_path}")
            return self._image_error

    # ═══════════════════════════════════════════════════════
    # 标注绘制
    # ═══════════════════════════════════════════════════════

    def _get_class_colors(self, n_classes: int) -> list[list[int]]:
        """获取缓存的类颜色列表。

        Args:
            n_classes: 类别数量。

        Returns:
            ``[[R,G,B], ...]`` 颜色列表，每种颜色对应一个类别。
        """
        if n_classes not in self._annotation_colors:
            self._annotation_colors[n_classes] = generate_distinct_colors(n_classes)
        return self._annotation_colors[n_classes]

    def _draw_annotations(
        self,
        painter: QPainter,
        image_info,
        img_rect: QRect,
    ) -> None:
        """在缩略图区域绘制标注叠加层。

        先绘制预测标签（红色，底层），再绘制真实标签（类颜色，上层）。
        坐标从归一化 [0,1] 通过 ``scale`` + ``add_padding`` 变换到
        缩略图像素坐标。使用与画布一致的 ``draw_utils`` 绘制函数。

        Args:
            painter: Qt 绘制器。
            image_info: ImageInfo 实例（携带 annotations / pred_annotations）。
            img_rect: 缩略图在列表项中的实际显示矩形区域。
        """
        # 收集需要绘制的标注
        draw_list: list[tuple] = []
        pred_annotations = getattr(image_info, "pred_annotations", None)
        annotations = getattr(image_info, "annotations", None)
        if pred_annotations is not None:
            draw_list.append((pred_annotations, True))
        if annotations is not None:
            draw_list.append((annotations, False))

        if not draw_list:
            return

        w, h = image_info.width, image_info.height
        if w <= 0 or h <= 0:
            return

        # 从真实标注获取类别数量（用于颜色生成）
        ref = annotations if annotations is not None else pred_annotations
        n_cls = len(ref.class_names) if ref is not None else 1
        n_cls = max(n_cls, 1)
        colors = self._get_class_colors(n_cls)

        painter.save()

        for instances, is_pred in draw_list:
            # 深拷贝后变换坐标 → 缩略图像素坐标
            inst = copy.deepcopy(instances)
            inst.transform_coords(
                img_rect.width(), img_rect.height(),
                img_rect.x(), img_rect.y(),
                image_info.width, image_info.height,
            )
            # 确保 bboxes 可用（从 segments/keypoints/obbs 推导）
            inst.getBoundingRect()

            # 缩略图参数：细线、小点、无标签
            draw_bboxes(painter, inst, colors, pred=is_pred,
                         line_width=1, corner_size=0, show_labels=False)
            draw_segments(painter, inst, colors, pred=is_pred,
                           line_width=1, show_labels=False)
            draw_keypoints(painter, inst, colors, pred=is_pred,
                            point_size=2, show_labels=False)
            draw_obbs(painter, inst, colors, pred=is_pred,
                       line_width=1, show_controls=False)
            # 分类标签：放在「已标注/未标注」标识下方，避免左上角重合
            # 标识约 16px 高（option 顶 +4），缩略图顶约 +5，再留一行字高作间距
            draw_classify(painter, inst, pred=is_pred,
                           x=img_rect.x(), y=img_rect.y() + 28,
                           font_size=12)

        painter.restore()

    # ═══════════════════════════════════════════════════════
    # 标注状态判断
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _is_annotated(image_info) -> bool:
        """检查图像是否有真实标注。

        Args:
            image_info: ImageInfo 实例。

        Returns:
            True 表示存在至少一个标注实例（bbox / segment / keypoint / obb / classify）。
        """
        if image_info is None:
            return False
        ann = image_info.annotations
        if ann is None:
            return False
        if len(ann) > 0:
            return True
        if ann.segments is not None and len(ann.segments) > 0:
            return True
        if ann.keypoints is not None and len(ann.keypoints) > 0:
            return True
        if ann.obbs is not None and len(ann.obbs) > 0:
            return True
        if ann.classify_cls >= 0:
            return True
        return False

    def set_show_annotations(self, show: bool) -> None:
        """控制是否在缩略图上绘制标注叠加层。

        Args:
            show: True 表示绘制，False 表示隐藏。
        """
        self._show_annotations = show

    # ═══════════════════════════════════════════════════════
    # 绘制
    # ═══════════════════════════════════════════════════════

    # ── 数据集名称映射 ──────────────────────────────────
    _DATASET_LABELS: dict[str, str] = {
        "train": "训练集",
        "val": "验证集",
        "not_train": "非训练集",
    }

    def paint(self, painter: QPainter, option, index: QModelIndex | QPersistentModelIndex) -> None:
        """绘制单个列表项。

        绘制顺序：
        1. 背景纹理。
        2. 原图缩放（居中、等比缩放）—— 从 FilePathRole 获取全路径后按需加载。
        3. 标注状态标识（已标注项左上角绿色圆点 + "已标注" 文字）。
        4. 数据集名称（右下角覆盖文字）。
        5. 标注叠加层（预测标签 + 真实标签）—— 使用 draw_utils 绘制函数。
        6. 状态蒙层（选中/悬停）—— 图像之上，为整个区域叠加半透明色调。
        7. 文件名叠加层（底部半透明条 + 文字，已标注用绿色系，未标注用蓝色系）。

        使用视口裁剪优化：完全在视口外的项跳过绘制。

        Args:
            painter: QPainter 绘制上下文。
            option: QStyleOptionViewItem，包含绘制区域和状态信息。
            index: 数据模型索引。
        """
        # 视口裁剪优化：跳过不可见的项
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return

        painter.save()

        # 1. 绘制背景纹理
        painter.drawPixmap(option.rect, self.background)

        bottom_bar_h = 20

        # 2. 原图缩放绘制（从 FilePathRole 获取全路径，按需加载并缩放）
        image_path = index.data(ImageListModel.FilePathRole)
        pixmap = self._get_scaled_image(image_path) if image_path else self._image_holder

        # 提前获取 image_info，供缩略图标注状态标识和底部状态条使用
        image_info = index.data(Qt.ItemDataRole.UserRole)
        is_annotated = self._is_annotated(image_info)

        if pixmap and not pixmap.isNull():
            h = pixmap.height()
            w = pixmap.width()
            # 可用区域：预留底部 bottom_bar_h 给文字，左右各 5px 边距
            show_h = option.rect.height() - bottom_bar_h
            show_w = option.rect.width() - 10
            # 计算等比缩放比例（取宽度和高度比例的较小值）
            s = min(show_h / h, show_w / w) if h > 0 and w > 0 else 1.0
            w = int(w * s)
            h = int(h * s)
            # 居中定位（顶部留 5px 边距）
            img_rect = option.rect.adjusted(
                5 + (show_w - w) // 2,
                5 + (show_h - h) // 2,
                0, 0,
            )
            img_rect.setWidth(w)
            img_rect.setHeight(h)
            painter.drawPixmap(img_rect, pixmap)

            # ── 标注状态标识（整个绘制区左上角） ──
            indicator_x = option.rect.x() + 4
            indicator_y = option.rect.y() + 4
            if is_annotated:
                bg_color = QColor(0, 160, 80, 180)
                text = "已标注"
            else:
                bg_color = QColor(200, 120, 40, 180)
                text = "未标注"
            # 半透明圆角背景
            painter.setBrush(bg_color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(indicator_x, indicator_y, 44, 16, 6, 6)
            # 白色文字
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(
                indicator_x, indicator_y, 44, 16,
                Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter,
                text,
            )

            # 3. 数据集名称（绘制区右上角，半透明背景）
            if image_info is not None:
                train_val = getattr(image_info, "train_val", "")
                dataset_label = self._DATASET_LABELS.get(train_val, train_val)
                if dataset_label:
                    font = painter.font()
                    font.setPointSize(8)
                    painter.setFont(font)
                    # 根据文字宽度动态计算背景宽度
                    text_width = painter.fontMetrics().horizontalAdvance(dataset_label) + 12
                    label_x = option.rect.x() + option.rect.width() - text_width - 4
                    label_y = option.rect.y() + 4
                    # 半透明背景
                    painter.setBrush(QColor(0, 0, 0, 140))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawRoundedRect(label_x, label_y, text_width, 16, 6, 6)
                    # 白色文字
                    painter.setPen(QColor(200, 220, 255))
                    painter.drawText(
                        label_x, label_y, text_width, 16,
                        Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter,
                        dataset_label,
                    )

                # 4. 标注叠加层（预测标签 → 真实标签）
                if self._show_annotations:
                    self._draw_annotations(painter, image_info, img_rect)

        # 5. 状态蒙层（图像之上，为整个缩略图区域叠加选中/悬停色调）
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(26, 72, 95, 180))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))
            self.hover_row = index.row()

        # 6. 文件名叠加层（底部）—— 已标注用绿色，未标注用蓝色
        filename = index.data(Qt.ItemDataRole.DisplayRole)
        if filename:
            font = painter.font()
            font.setPointSize(10)
            painter.setFont(font)
            text_rect = option.rect.adjusted(0, option.rect.height() - bottom_bar_h, 0, 0)
            text_rect.setHeight(bottom_bar_h)
            if is_annotated:
                painter.fillRect(text_rect, QColor(0, 120, 60, 160))
                painter.setPen(QColor(120, 255, 180))
            else:
                painter.fillRect(text_rect, QColor(26, 72, 95, 150))
                painter.setPen(QColor(0, 255, 157))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, filename)

        painter.restore()

    # ═══════════════════════════════════════════════════════
    # 动态尺寸
    # ═══════════════════════════════════════════════════════

    def set_item_height(self, height: int) -> None:
        """根据视口高度自适应列表项尺寸，宽度按原比例缩放。

        尺寸变化时清空图像缓存，以便按新尺寸重新缩放原图。

        Args:
            height: 目标高度（通常来自 QListView.viewport().height()）。
        """
        if height < 50:  # 最小高度保护
            return
        new_size = QSize(height, height)
        if self._item_size != new_size:
            self._item_size = new_size
            self._image_cache.clear()  # 尺寸变化，清除缓存以新尺寸重新缩放
            parent = self.parent()
            if parent is not None:
                parent.scheduleDelayedItemsLayout()

    def sizeHint(self, option, index) -> QSize:
        """返回列表项的推荐尺寸。

        Args:
            option: QStyleOptionViewItem。
            index: 数据模型索引。

        Returns:
            动态尺寸，高度由 set_item_height() 设定，宽度保持比例。
        """
        return self._item_size
