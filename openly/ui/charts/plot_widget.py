"""图表控件模块 —— matplotlib 和 pyqtgraph 绘图组件。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtGui import QFont


class QFigure(FigureCanvas):
    """基于 matplotlib Figure 的 Qt 画布控件。"""

    def __init__(self, width: float = 5, height: float = 4, dpi: int = 150) -> None:
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)


class PgPlotWidget(pg.PlotWidget):
    """基于 pyqtgraph 的实时指标绘图控件。

    支持从 CSV 文件加载历史数据，并实时添加新数据点。
    """

    # 默认线条颜色循环
    PEN_COLORS = (
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 165, 0),
        (128, 0, 128),
        (0, 255, 255),
        (255, 192, 203),
        (128, 128, 128),
    )

    def __init__(
        self,
        parent=None,
        background: str = "default",
        plotItem=None,
        **kargs,
    ) -> None:
        super().__init__(parent, background, plotItem, **kargs)
        self.lines: dict = {}
        self.x_data: list = []
        self.y_data: dict = {}
        self._base_title: str = ""  # 基准标题（不含均值后缀）

        pg.setConfigOption("antialias", False)
        # 左键拖拽平移画面，右键拖拽缩放
        self.getViewBox().setMouseMode(pg.ViewBox.PanMode)
        self.setMouseEnabled(x=True, y=True)
        self.showGrid(x=True, y=True)
        self.addLegend(offset=(0, 0))

    @staticmethod
    def _strip_mu_suffix(title: str) -> str:
        """去掉标题中已有的 ``μ=`` 均值后缀，避免叠加。"""
        marker = "  μ="
        if marker in title:
            return title.split(marker, 1)[0]
        # 旧 bug 残留：标题只剩 ``μ=...`` / ``μ=... μ=...``
        if title.lstrip().startswith("μ="):
            return ""
        return title

    def _capture_base_title_if_needed(self) -> None:
        """在标题仍可用时捕获不含均值后缀的基准标题。

        仅接受非空文本；空串保持未捕获状态，避免后续把 ``μ=...`` 误当成基准。
        """
        if self._base_title:
            return
        text = self._strip_mu_suffix(
            self.getPlotItem().titleLabel.text or "",
        ).strip()
        if text:
            self._base_title = text

    def _restore_base_title(self) -> None:
        """恢复基准标题（无数据或重置时调用，不清空原标题）。"""
        self._capture_base_title_if_needed()
        if self._base_title:
            self.getPlotItem().setTitle(self._base_title)

    def load_initial_data(self, metrics_csv) -> None:
        """从 CSV 文件加载历史数据并绘图。

        Args:
            metrics_csv: CSV 文件 Path 对象。
        """
        self._reset_plot()

        if not metrics_csv.exists():
            plot_item = self.getPlotItem()
            plot_item.setLabel("bottom", "")
            plot_item.setLabel("left", "")
            self._restore_base_title()
            return

        font = QFont("Times", 10)
        self.getAxis("left").setTickFont(font)
        self.getAxis("bottom").setTickFont(font)

        data = pd.read_csv(metrics_csv)
        s = [x.strip() for x in data.columns]
        self.x_data = data.values[:, 0].tolist()
        self.y_data = {}

        for i, col_name in enumerate(s[1:]):
            col_name = col_name.lower()
            y = np.array(data.values[:, i + 1].astype("float"), dtype=np.float32)
            self.y_data[col_name] = y.tolist()
            pen_color = self.PEN_COLORS[i % len(self.PEN_COLORS)]

            if col_name not in self.lines:
                self.lines[col_name] = self.plot(
                    self.x_data,
                    self.y_data[col_name],
                    pen=pg.mkPen(pen_color, width=2),
                    name=col_name,
                )
            else:
                self.lines[col_name].setData(self.x_data, self.y_data[col_name])

        self._update_title()

    def load_data(self, data: dict[int, dict[str, float]]) -> None:
        """从内存数据字典加载历史数据并绘图。

        Args:
            data: epoch → 指标字典的映射，如 ``{1: {"loss": 0.5}, 2: {"loss": 0.3}}``。
        """
        self._reset_plot()

        if not data:
            plot_item = self.getPlotItem()
            plot_item.setLabel("bottom", "")
            plot_item.setLabel("left", "")
            self._restore_base_title()
            return

        font = QFont("Times", 10)
        self.getAxis("left").setTickFont(font)
        self.getAxis("bottom").setTickFont(font)

        self.x_data = sorted(data.keys())
        # 收集所有列名，保持出现顺序
        col_names: list[str] = []
        for epoch_data in data.values():
            for name in epoch_data:
                if name not in col_names:
                    col_names.append(name)

        for i, col_name in enumerate(col_names):
            self.y_data[col_name] = [
                data.get(epoch, {}).get(col_name, float("nan"))
                for epoch in self.x_data
            ]
            pen_color = self.PEN_COLORS[i % len(self.PEN_COLORS)]
            if col_name not in self.lines:
                self.lines[col_name] = self.plot(
                    self.x_data,
                    self.y_data[col_name],
                    pen=pg.mkPen(pen_color, width=2),
                    name=col_name,
                    connect="finite",
                )
            else:
                self.lines[col_name].setData(
                    self.x_data, self.y_data[col_name], connect="finite",
                )

        self._update_title()

    def _reset_plot(self) -> None:
        """重置图表状态。"""
        # 清空前先锁住基准标题，避免后续空数据路径丢失中文标题
        self._capture_base_title_if_needed()
        self.clear()
        self.lines = {}
        self.x_data = []
        self.y_data = {}
        self._restore_base_title()

    def _update_title(self) -> None:
        """用最后一个 epoch 所有曲线的均值更新标题后缀。

        标题格式：``基准标题  μ=均值``。首次调用时自动捕获 setTitle 设置的基准标题。
        """
        self._capture_base_title_if_needed()

        if not self.y_data:
            return

        last_values = []
        for values in self.y_data.values():
            if values:
                v = values[-1]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    last_values.append(v)

        if last_values:
            avg = sum(last_values) / len(last_values)
            prefix = self._base_title or self._strip_mu_suffix(
                self.getPlotItem().titleLabel.text or "",
            ).strip()
            title = f"{prefix}  μ={avg:.4f}".strip() if prefix else f"μ={avg:.4f}"
            self.getPlotItem().setTitle(title)

    def add_data(self, epoch: float, new_data: dict) -> None:
        """添加新数据点并更新图表。

        Args:
            epoch: x 轴值（epoch 数）。
            new_data: 指标名称到值的字典，例如 ``{"train_loss": 0.5}``。
        """
        self.x_data.append(epoch)
        n = len(self.x_data)

        for i, (key, value) in enumerate(new_data.items()):
            key = key.lower()
            # 缺测点用 nan：pyqtgraph 对 list 中的 None 会在 boundingRect 崩溃
            y = float(value) if value is not None else float("nan")
            if key not in self.y_data:
                self.y_data[key] = [float("nan")] * (n - 1)
            self.y_data[key].append(y)

            ys = self.y_data[key]
            if key not in self.lines:
                pen_color = self.PEN_COLORS[i % len(self.PEN_COLORS)]
                self.lines[key] = self.plot(
                    self.x_data,
                    ys,
                    pen=pg.mkPen(pen_color, width=2),
                    name=key,
                    connect="finite",
                )
            else:
                self.lines[key].setData(self.x_data, ys, connect="finite")

        # 本轮未出现的曲线补 nan，保持与 x_data 等长
        for other_vals in self.y_data.values():
            if len(other_vals) < n:
                other_vals.extend([float("nan")] * (n - len(other_vals)))

        self._update_title()

    # 向后兼容别名
    addData = add_data


class HistFigure(QFigure):
    """图像直方图绘制控件。"""

    @staticmethod
    def _plot_threaded(hist, img, c) -> None:
        """在线程中绘制直方图（由 ultralytics @threaded 装饰器调度）。"""
        import cv2
        from openly.share.ops.plotting import plt_settings
        from openly.share.ops.threading import threaded

        @threaded
        @plt_settings(backend="QtAgg")
        def _plot(hist_obj, img_arr, channel):
            hist_obj.fig.clf()
            ax = hist_obj.fig.add_subplot(111)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            hist_obj.fig.subplots_adjust(
                left=0, bottom=0, right=1, top=1, hspace=0.1, wspace=0.1
            )
            ax.set_xlim((0, 255))
            ax.xaxis.set_visible(False)
            ax.yaxis.set_visible(False)

            color_map = {
                "RGB": ("gray", cv2.COLOR_BGR2GRAY),
                "R": ("red", None),
                "G": ("green", None),
                "B": ("blue", None),
            }
            if channel == "RGB":
                img_arr = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)
                plot_color = "black"
            elif channel == "R":
                img_arr = img_arr[:, :, 2]
                plot_color = "red"
            elif channel == "G":
                img_arr = img_arr[:, :, 1]
                plot_color = "green"
            elif channel == "B":
                img_arr = img_arr[:, :, 0]
                plot_color = "blue"
            else:
                plot_color = "black"

            ax.hist(img_arr.ravel(), 256, [0, 256], color=plot_color)
            hist_obj.fig.canvas.draw()
            hist_obj.fig.canvas.flush_events()

        _plot(hist, img, c)

    def plot(self, img, c: str) -> None:
        """绘制直方图（线程安全）。

        Args:
            img: numpy 数组图像。
            c: 通道名（"RGB"、"R"、"G"、"B"）。
        """
        self._plot_threaded(self, img, c)
