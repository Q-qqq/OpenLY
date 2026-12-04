# UI 框架

`openly/ui/` 是和具体业务模块无关的界面层：无边框窗口、统一对话框、画布、图表和一批控件。业务 View 可以 import 这里，这里不 import `openly.modules`。

总览见 [项目架构](../architecture.md)。弹窗的使用约定见 [日志与反馈](../logging.md)。

## 目录

```
ui/
├── framework/          # 窗口、对话框、图标、缩放
├── widgets/            # 画布、滑条、列表、标签绘制
├── charts/             # 损失曲线
└── commons/            # QSS、绑定、文件对话框、防抖
```

## 窗口

`MainWindow`（`framework/base_window.py`）和 `FramelessDialog`（`framework/base_dialog.py`）都混入 `ResizableWindowMixin`。无边框下的拖拽缩放、标题栏按钮由 mixin 和 `WindowBorder` 提供。主窗口在 `setupUi` 之后调用 `init()` 把标题栏接上。

对话框一律用 `framework/dialogs.py`，不要用 `QMessageBox` / `QInputDialog`：

| 类 | 用途 |
|---|---|
| `MessageDialog` | information / warning / critical / question |
| `InputDialog` | 文本、密码、整数、浮点、下拉、多行 |
| `WaitDialog` | 阻塞等待提示 |
| `ProgressBarDialog` | 带进度条的等待（`ui/progressbar_dialog.py`） |

图标集中在 `framework/icons.py`：`LogoIcon`、`MenuIcon`、`LabelIcon`。鼠标缩放光标方向在 `framework/cursor.py`。

## 画布

`widgets/canvas/canvas.py` 的 `AnnotationCanvas` 是标注面板里的那块图。它只管读图、缩放、平移和把鼠标事件交给当前 Tool。`CoordinateTransform` 做控件坐标和图像坐标的换算。

`BaseTool`（`canvas/tool_base.py`）是接口，不含数据和信号。实现在标注模块的 `AnnotationTool`。画布 `paintEvent` 包了 try/except，因为 Qt 会吞掉绘制异常。

`widgets/labels/` 是另一类「在 QLabel 上画」的控件，混淆矩阵用 `ConfusionMatrixLabel`。几何辅助（线段工具等）在 `widgets/geometry.py` 和 `widgets/draw_utils.py`。

## 控件

| 类 | 文件 | 用途 |
|---|---|---|
| `EditableListWidget` | `editable_list.py` | 可编辑字符串列表（标注类别） |
| `install_smooth_scroll` | `commons/smooth_scroll.py` | 应用级像素滚动，启动时装一次 |
| `SegmentedControl` | `segmented_control.py` | 分段切换 |
| `ToggleSwitch` | `toggle_switch.py` | 开关 |
| `SliderInput` | `slider_input.py` | 滑条加数值 |
| `QRangeSlider` | `range_slider.py` | 双头范围 |
| `CollapsibleBox` | `collapsible_box.py` | 可折叠分组 |
| `BindingGroup` | `commons/binding.py` | 控件和属性的双向绑定 |

业务模块里的列表 delegate（图像、实验、项目）留在各自的 `views/`，不放进 `ui/widgets/`。

`install_smooth_scroll(app)` 在创建 `QApplication` 之后调用一次。之后出现的列表、文本框和 `QScrollArea`，滚轮都按像素缓动，不再按整项跳。一格默认 40 像素；控件的 `smooth_scroll_step` 可改这一格的像素数，`smooth_scroll` 设为 False 则不接管。纵向没有可滚动范围时（图像列表这种单行），滚轮改走横向。曲线图是 `QGraphicsView`，滚轮仍用于缩放，不经过这里。

## 图表

`charts/plot_widget.py` 提供 `PgPlotWidget`（pyqtgraph，训练损失和指标曲线）和基于 matplotlib 的 `QFigure` / `HistFigure`。训练面板引用这里，曲线数据由训练 VM 的信号推过来，图控件不读 CSV。

## 样式和杂项

`commons/qss_loader.py` 的 `load_qss_style_sheet(app, style, root)` 按样式名加载 `resources/styles/<style>.qss`。现有两套：`technology.qss`、`cute.qss`。样式名存在 `AppSettings.style`。

`commons/file_dialogs.py` 是选文件、选目录的封装。`debounce_qt.py` 给搜索框这类连续输入用。`widget_utils.py`、`progress_effect.py` 是小的控件辅助。

`framework/retranslate_mixin.py` 的 `RetranslateMixin` 接 `LanguageChange`：调用 `ui.retranslateUi` 与子类 `retranslate()`，并按 `sizeHint` 加宽窗口。`MainWindow` / `FramelessDialog` 已混入。带文字的按钮和标签不要 `setFixedWidth`；图标按钮可固定尺寸。英文通常更长，短句翻译用短词（Train、Stop）。

改一个业务对话框的布局，改该模块自己的 `.ui`。改所有对话框共用的边框、按钮、标题栏，才改 `framework/`。
