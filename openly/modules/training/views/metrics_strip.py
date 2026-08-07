"""紧凑型多曲线指标控件 —— QPainter 自绘迷你折线图。

替代 pyqtgraph 的 ``PgPlotWidget`` + ``QTabWidget`` 组合，
将 loss / precision / recall / mAP 四指标压缩为 4 行等高的
迷你 sparkline，信息密度高，科技感强。

每个指标类别支持多条子曲线叠加显示，
通过颜色深浅 + 线型（实线/虚线）区分不同子曲线。

每行结构::

    ┌──────────────────────────────────────────────────────────┐
    │ loss   0.0234  ───╱╲─────╲───            ─ box_loss     │
    │                ╱    ╲    ╲               - - cls_loss   │
    │ min:0.01 max:0.05                         ·· dfl_loss  │
    ├──────────────────────────────────────────────────────────┤
    │ prec   0.8521  ─────╱╲──────             ─ precision(B) │
    │                   ╱    ╲                                │
    │ min:0.75 max:0.92                                       │
    ├──────────────────────────────────────────────────────────┤
    │ rec    0.7903  ────╱╲───────            ─ recall(B)     │
    │                  ╱    ╲                                 │
    │ min:0.70 max:0.85                                       │
    ├──────────────────────────────────────────────────────────┤
    │ mAP    0.6234  ──╱╲────────             ─ mAP50(B)      │
    │                ╱    ╲                    - - mAP50-95(B) │
    │ min:0.50 max:0.68                                       │
    └──────────────────────────────────────────────────────────┘

配色与 ``technology.qss`` 一致。
"""

from __future__ import annotations

from PySide6.QtCore import Property, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget


class MetricsStripWidget(QWidget):
    """多曲线紧凑指标控件，QPainter 自绘。

    每行叠加多条子曲线，通过颜色深浅 + 线型区分。
    左侧显示类别名和当前值，右侧绘制迷你折线图 + 图例。

    配色与 technology.qss 一致：
    - loss:      #ff355e 红 (5 档)
    - precision: #3d7afe 蓝 (5 档)
    - recall:    #00f3e6 青 (5 档)
    - mAP:       #00ff9d 绿 (5 档)
    """

    # ── 每行高度（含图例空间） ──
    ROW_HEIGHT = 68

    # ── 图表区域左边界 ──
    CHART_LEFT = 150

    # ── 图例区域右边界 ──
    LEGEND_LEFT = 310

    # ── 最多保留的数据点数 ──
    MAX_POINTS = 200

    # ── 指标显示名 ──
    METRIC_LABELS: dict[str, str] = {
        "loss": "loss",
        "precision": "prec",
        "recall": "rec",
        "mAP": "mAP",
    }

    # ── 显示顺序 ──
    METRIC_ORDER: list[str] = ["loss", "precision", "recall", "mAP"]

    # ── 默认基准色（technology.qss 同源色值） ──
    DEFAULT_COLORS: dict[str, QColor] = {
        "loss":      QColor(255, 53, 94),   # #ff355e
        "precision": QColor(61, 122, 254),  # #3d7afe
        "recall":    QColor(0, 243, 230),   # #00f3e6
        "mAP":       QColor(0, 255, 157),   # #00ff9d
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        """初始化曲线控件。

        Args:
            parent: 父控件。
        """
        super().__init__(parent)
        self.setMinimumHeight(self.ROW_HEIGHT * 4)

        # ── 数据存储：{category: {sub_name: [value, ...]}} ──
        self._data: dict[str, dict[str, list[float]]] = {
            k: {} for k in self.METRIC_ORDER
        }
        self._epochs: list[int] = []

        # ── 字体 ──
        self._label_font = QFont("Consolas", 10, QFont.Weight.Bold)
        self._value_font = QFont("Consolas", 9)
        self._grid_font = QFont("Consolas", 7)
        self._legend_font = QFont("Consolas", 7)

        # ── 背景色 ──
        self._bg_color = QColor(10, 14, 23)

        # ── 每条指标曲线的基准色（可由 QSS qproperty-* 覆写） ──
        self._loss_color = QColor(self.DEFAULT_COLORS["loss"])
        self._precision_color = QColor(self.DEFAULT_COLORS["precision"])
        self._recall_color = QColor(self.DEFAULT_COLORS["recall"])
        self._mAP_color = QColor(self.DEFAULT_COLORS["mAP"])

        # ── 从基准色推导 5 档明度调色板 ──
        self._palettes: dict[str, list[QColor]] = {}
        self._rebuild_palettes()

    # ═══════════════════════════════════════════════════════
    # QSS 可设置的颜色属性（qproperty-* 语法）
    # ═══════════════════════════════════════════════════════

    @Property(QColor)
    def lossColor(self) -> QColor:
        """损失曲线的基准色（可由 QSS 覆写）。"""
        return self._loss_color

    @lossColor.setter
    def lossColor(self, color: QColor) -> None:
        self._loss_color = QColor(color)
        self._rebuild_palettes()

    @Property(QColor)
    def precisionColor(self) -> QColor:
        """precision 曲线的基准色（可由 QSS 覆写）。"""
        return self._precision_color

    @precisionColor.setter
    def precisionColor(self, color: QColor) -> None:
        self._precision_color = QColor(color)
        self._rebuild_palettes()

    @Property(QColor)
    def recallColor(self) -> QColor:
        """recall 曲线的基准色（可由 QSS 覆写）。"""
        return self._recall_color

    @recallColor.setter
    def recallColor(self, color: QColor) -> None:
        self._recall_color = QColor(color)
        self._rebuild_palettes()

    @Property(QColor)
    def mAPColor(self) -> QColor:
        """mAP 曲线的基准色（可由 QSS 覆写）。"""
        return self._mAP_color

    @mAPColor.setter
    def mAPColor(self, color: QColor) -> None:
        self._mAP_color = QColor(color)
        self._rebuild_palettes()

    # ═══════════════════════════════════════════════════════
    # 颜色工具
    # ═══════════════════════════════════════════════════════

    def _rebuild_palettes(self) -> None:
        """从各属性基准色推导 5 档明度调色板（100% → 80% → 65% → 50% → 40%）。

        每档按 HSL 明度线性插值生成，而非简单 RGB 乘系数，
        保证色相不变，视觉层次均匀。
        """
        self._palettes = {
            "loss":      self._derive_palette(self._loss_color),
            "precision": self._derive_palette(self._precision_color),
            "recall":    self._derive_palette(self._recall_color),
            "mAP":       self._derive_palette(self._mAP_color),
        }
        self.update()

    @staticmethod
    def _derive_palette(base: QColor, levels: int = 5) -> list[QColor]:
        """从基准色推导多档明度调色板。

        Args:
            base: 基准色。
            levels: 档位数（默认 5 档）。

        Returns:
            明度递降的颜色列表。
        """
        # 各档明度系数：100% → 80% → 65% → 50% → 40%
        lightness_factors = [1.0, 0.80, 0.65, 0.50, 0.40]
        palette: list[QColor] = []
        for factor in lightness_factors[:levels]:
            c = QColor(base)
            # HSL 明度插值：在基准色明度和目标明度之间
            h, s, l, a = c.getHsl()
            target_l = max(0, min(255, int(l * factor + 255 * (1 - factor) * 0.5)))
            c.setHsl(h, s, target_l, a)
            palette.append(c)
        return palette

    # ═══════════════════════════════════════════════════════
    # 公开 API
    # ═══════════════════════════════════════════════════════

    def add_epoch(
        self, epoch: int, metrics: dict[str, dict[str, float]]
    ) -> None:
        """追加一个 epoch 的所有指标数据并刷新显示。

        Args:
            epoch: epoch 编号。
            metrics: {category: {sub_name: value}}。
                例: {"loss": {"train/box_loss": 0.5, "train/cls_loss": 0.3},
                     "precision": {"metrics/precision(B)": 0.85}}
        """
        self._epochs.append(epoch)

        for category in self.METRIC_ORDER:
            sub_data = metrics.get(category, {})
            if not sub_data:
                continue
            cat_store = self._data[category]
            for sub_name, value in sub_data.items():
                if sub_name not in cat_store:
                    cat_store[sub_name] = []
                cat_store[sub_name].append(value)
            # 该类别中未在此 epoch 出现的子曲线补 None（保持对齐）
            for existing_name in cat_store:
                if existing_name not in sub_data:
                    cat_store[existing_name].append(None)  # type: ignore[arg-type]

        # ── 裁剪旧数据 ──
        if len(self._epochs) > self.MAX_POINTS:
            self._epochs = self._epochs[-self.MAX_POINTS:]
            for category in self.METRIC_ORDER:
                for sub_name in self._data[category]:
                    self._data[category][sub_name] = (
                        self._data[category][sub_name][-self.MAX_POINTS:]
                    )

        self.update()

    def load_history(
        self,
        loss_data: dict[int, dict[str, float]] | None = None,
        precision_data: dict[int, dict[str, float]] | None = None,
        recall_data: dict[int, dict[str, float]] | None = None,
        map_data: dict[int, dict[str, float]] | None = None,
    ) -> None:
        """从历史数据批量加载所有指标曲线。

        每个参数为 ``{epoch: {sub_name: value}}`` 格式的字典。
        传递 None 表示该类别无历史数据。

        Args:
            loss_data: 损失历史数据。
            precision_data: 精确率历史数据。
            recall_data: 召回率历史数据。
            map_data: mAP 历史数据。
        """
        data_map: dict[str, dict[int, dict[str, float]] | None] = {
            "loss": loss_data,
            "precision": precision_data,
            "recall": recall_data,
            "mAP": map_data,
        }

        # ── 收集所有 epoch ──
        all_epochs: set[int] = set()
        for src in data_map.values():
            if src:
                all_epochs.update(src.keys())
        self._epochs = sorted(all_epochs)

        # ── 按类别逐 epoch 提取子曲线 ──
        for category in self.METRIC_ORDER:
            self._data[category] = {}
            src = data_map.get(category)
            if not src:
                continue
            # 第一遍：发现所有子曲线名
            all_sub_names: set[str] = set()
            for epoch_data in src.values():
                all_sub_names.update(epoch_data.keys())
            # 第二遍：逐 epoch 填充值，缺值补 None
            for sub_name in sorted(all_sub_names):
                values: list[float | None] = []
                for epoch in self._epochs:
                    epoch_data = src.get(epoch, {})
                    values.append(epoch_data.get(sub_name))
                # 过滤掉全 None 的子曲线
                if any(v is not None for v in values):
                    self._data[category][sub_name] = values  # type: ignore[assignment]

        self.update()

    # ═══════════════════════════════════════════════════════
    # 绘制入口
    # ═══════════════════════════════════════════════════════

    def paintEvent(self, event) -> None:
        """QPainter 自绘 4 行迷你折线图。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # ── 背景 ──
        painter.fillRect(self.rect(), self._bg_color)

        w = self.width()
        row_h = self.ROW_HEIGHT

        for i, category in enumerate(self.METRIC_ORDER):
            y0 = i * row_h
            sub_curves = self._data.get(category, {})
            self._draw_row(painter, category, sub_curves, y0, row_h, w)

    # ═══════════════════════════════════════════════════════
    # 行绘制
    # ═══════════════════════════════════════════════════════

    def _draw_row(
        self,
        painter: QPainter,
        category: str,
        sub_curves: dict[str, list[float | None]],
        y0: int,
        row_h: int,
        width: int,
    ) -> None:
        """绘制单行：分隔线 + 标签 + 当前值 + sparkline + 图例。

        Args:
            painter: QPainter 实例。
            category: 指标类别键名。
            sub_curves: 子曲线名 → 值列表。
            y0: 行起始 y 坐标。
            row_h: 行高度。
            width: 控件宽度。
        """
        # ── 行分隔线 ──
        painter.setPen(QPen(QColor(61, 122, 254, 40), 1))
        painter.drawLine(0, y0, width, y0)

        # ── 左侧：类别名 ──
        palette = self._palettes.get(category, self._palettes.get("loss", []))
        base_color = palette[0]
        label = self.METRIC_LABELS.get(category, category)
        painter.setPen(base_color)
        painter.setFont(self._label_font)
        painter.drawText(8, y0 + 20, label)

        # ── min / max ──
        all_values = [
            v
            for vals in sub_curves.values()
            for v in vals
            if v is not None
        ]
        if all_values:
            min_v = min(all_values)
            max_v = max(all_values)
            painter.setPen(QColor(136, 136, 136))
            painter.setFont(self._grid_font)
            painter.drawText(56, y0 + 36, f"min:{min_v:.4f}")
            painter.drawText(56, y0 + 48, f"max:{max_v:.4f}")

        # ── 当前值（每个子曲线的最后有效值） ──
        if sub_curves:
            painter.setFont(self._value_font)
            value_y = y0 + 18
            for idx, (sub_name, vals) in enumerate(sub_curves.items()):
                # 找最后一个非 None 值
                last_val = None
                for v in reversed(vals):
                    if v is not None:
                        last_val = v
                        break
                if last_val is not None:
                    color_idx = min(idx, len(palette) - 1)
                    val_color = palette[color_idx].lighter(120)
                    painter.setPen(val_color)
                    painter.drawText(56, value_y, f"{last_val:.4f}")
                    value_y += 12  # 每个子曲线值占一行
                    if value_y > y0 + 60:
                        break  # 最多显示 4 个子值，避免溢出

        # ── sparkline 区域 ──
        chart_x = self.CHART_LEFT
        chart_w = self.LEGEND_LEFT - chart_x - 10
        chart_y0 = y0 + 6
        chart_h = row_h - 12

        if sub_curves and self._epochs:
            self._draw_sparklines(
                painter, sub_curves, category, palette,
                QRectF(chart_x, chart_y0, chart_w, chart_h),
            )

        # ── 图例 ──
        if sub_curves and self._epochs:
            self._draw_legend(
                painter, sub_curves, palette, category,
                self.LEGEND_LEFT, y0, width - self.LEGEND_LEFT - 8, row_h,
            )

    # ═══════════════════════════════════════════════════════
    # sparkline 绘制（多曲线叠加）
    # ═══════════════════════════════════════════════════════

    def _draw_sparklines(
        self,
        painter: QPainter,
        sub_curves: dict[str, list[float | None]],
        category: str,
        palette: list[QColor],
        rect: QRectF,
    ) -> None:
        """在指定矩形区域内叠加绘制所有子曲线。

        Args:
            painter: QPainter 实例。
            sub_curves: 子曲线数据。
            category: 指标类别。
            palette: 该类别颜色调色板。
            rect: 图表矩形区域。
        """
        # ── 计算全局 min/max ──
        all_vals = [
            v
            for vals in sub_curves.values()
            for v in vals
            if v is not None
        ]
        if not all_vals:
            return
        min_v = min(all_vals)
        max_v = max(all_vals)
        _range = max_v - min_v if max_v != min_v else 1.0

        n = len(self._epochs)
        step_x = rect.width() / max(n - 1, 1)

        for idx, (sub_name, values) in enumerate(sub_curves.items()):
            # ── 过滤出连续的有效值段 ──
            valid_points: list[tuple[int, float]] = [
                (i, v) for i, v in enumerate(values) if v is not None
            ]
            if len(valid_points) < 2:
                continue

            color_idx = min(idx, len(palette) - 1)
            color = palette[color_idx]

            # ── 构建路径 ──
            path = QPainterPath()
            first_i, first_v = valid_points[0]
            first_x = rect.left() + first_i * step_x
            first_y = rect.bottom() - (first_v - min_v) / _range * rect.height()
            path.moveTo(QPointF(first_x, first_y))

            for i, v in valid_points[1:]:
                x = rect.left() + i * step_x
                y = rect.bottom() - (v - min_v) / _range * rect.height()
                path.lineTo(QPointF(x, y))

            # ── 底部渐变填充（仅第一条曲线画填充，避免重叠变暗） ──
            if idx == 0:
                fill_path = QPainterPath(path)
                # 补全到矩形底部
                last_x = rect.left() + valid_points[-1][0] * step_x
                fill_path.lineTo(last_x, rect.bottom())
                fill_path.lineTo(rect.left(), rect.bottom())
                fill_path.closeSubpath()

                gradient = QLinearGradient(0, rect.top(), 0, rect.bottom())
                fill_color = QColor(color)
                fill_color.setAlpha(40)
                gradient.setColorAt(0, fill_color)
                gradient.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 3))

                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(gradient))
                painter.drawPath(fill_path)

            # ── 折线 ──
            line_style = self._line_style(sub_name)
            pen = QPen(color, 1.2)
            pen.setStyle(line_style)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

    # ═══════════════════════════════════════════════════════
    # 图例绘制
    # ═══════════════════════════════════════════════════════

    def _draw_legend(
        self,
        painter: QPainter,
        sub_curves: dict[str, list[float | None]],
        palette: list[QColor],
        category: str,
        x: int,
        y0: int,
        legend_w: int,
        row_h: int,
    ) -> None:
        """在行右侧绘制紧凑图例。

        Args:
            painter: QPainter 实例。
            sub_curves: 子曲线数据。
            palette: 颜色调色板。
            category: 指标类别。
            x: 图例区左边界。
            y0: 行起始 y。
            legend_w: 图例区可用宽度。
            row_h: 行高度。
        """
        painter.setFont(self._legend_font)

        item_h = 14  # 每个图例项高度
        max_items = (row_h - 8) // item_h

        for idx, sub_name in enumerate(sub_curves.keys()):
            if idx >= max_items:
                break

            color_idx = min(idx, len(palette) - 1)
            color = palette[color_idx]
            line_style = self._line_style(sub_name)

            item_y = y0 + 10 + idx * item_h

            # ── 线段样本 ──
            pen = QPen(color, 1.2)
            pen.setStyle(line_style)
            painter.setPen(pen)
            sample_len = 16
            mid_y = item_y + item_h // 2 - 1
            painter.drawLine(x, mid_y, x + sample_len, mid_y)

            # ── 名称 ──
            short = self._short_name(sub_name)
            painter.setPen(color.lighter(120))
            painter.drawText(x + sample_len + 4, item_y + item_h - 3, short)

    # ═══════════════════════════════════════════════════════
    # 工具方法
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _line_style(sub_name: str) -> Qt.PenStyle:
        """根据子曲线名前缀决定线型。

        Args:
            sub_name: 子曲线全名。

        Returns:
            实线（train/*）或虚线（val/*）。
        """
        if sub_name.startswith("train/"):
            return Qt.PenStyle.SolidLine
        if sub_name.startswith("val/"):
            return Qt.PenStyle.DashLine
        return Qt.PenStyle.SolidLine

    @staticmethod
    def _short_name(sub_name: str) -> str:
        """从子曲线全名中提取简写名，用于图例显示。

        Args:
            sub_name: 子曲线全名（如 "train/box_loss" 或 "metrics/mAP50(B)"）。

        Returns:
            简写名（最多 10 字符）。
        """
        # 去除 common prefix
        name = sub_name
        for prefix in ("train/", "val/", "metrics/"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        # 截断到 10 字符
        if len(name) > 10:
            name = name[:9] + "…"
        return name
