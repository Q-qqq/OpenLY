# 标注模块

`openly/modules/annotation/` 负责当前图像上的标注交互：模式、类别、画布工具、撤销，以及铅笔 / 快速选区 / 色阶。会话状态在 Model，Tool 由 View 按任务创建后交给 ViewModel。ViewModel 不持有 widget，也不 import 具体 Tool 子类。

总览见 [项目架构](../architecture.md)。

## 目录

```
annotation/
├── contracts/          # AnnotationMode、快捷键表、绘制辅助
├── models/             # AnnotationSession、AnnotationHistory
├── viewmodels/         # AnnotationViewModel
├── views/              # AnnotationPanel、三个插件对话框及 .ui
├── tools/              # AnnotationTool 及按任务的子类、插件
└── services/           # 铅笔 / 快速选区 / 色阶 / SAM 预标注算法
```

## 会话状态

`AnnotationSession`（`models/annotation_session.py`）是模式和类别的唯一数据源，无 Qt。

| 字段 | 含义 | 生命周期 |
|---|---|---|
| `task` | 项目任务名 | 随项目保留 |
| `class_names` | 类别名列表 | 随项目保留，由数据集 `classes_changed` 更新 |
| `mode` | `AnnotationMode` | 换图、清空画布时复位 |
| `show_pred` / `show_true` | 是否显示预测 / 真实标注 | 同上，默认只显示真实 |
| `current_cls` | 当前类别索引 | 同上 |
| `has_image` | 画布是否有图 | 同上 |

`reset_view_state()` 只清视图级字段，保留 `task` 和 `class_names`。

`AnnotationMode`：`DISABLED`（禁止）、`EDIT`（只能改已有标签）、`CREATE`（只能新增，hit test 不生效）。

`AnnotationHistory` 最多 50 步，存 `AnnotationInstances` 快照。撤销 / 重做在 Tool 上执行，VM 的 `undo()` / `redo()` 转发给当前 Tool。

## ViewModel

`AnnotationViewModel` 持有 `_session` 和 `_tool`。Tool 只读 session 里的 mode / 显示开关 / 当前类别，写入由 VM 做校验。

对外信号：

| 信号 | 参数 | 谁在听 |
|---|---|---|
| `label_changed` | `AnnotationInstances` | Shell 接到 `DatasetViewModel.save_label` |
| `classes_changed` | `list` | 面板刷新类别列表 |
| `tool_changed` | 无 | View 把新 Tool 接到画布 |
| `tool_create_requested` | `task: str` | View 调 `create_annotation_tool` 再 `vm.set_tool` |
| `clear_requested` | 无 | View 清空画布 |
| `canvas_update_requested` | 无 | 种类切换后重绘 |
| `image_selected` | `path, classify_cls` | View 加载图像 |
| `class_selection_changed` | `int` | VM 修正选中类别时，View 同步高亮 |

进入项目走 `on_project_loaded(task)`：清空会话、记下任务、发 `tool_create_requested`。数据集选中图像走 `on_image_selected(payload)`，payload 里带真实标注和预测标注。选区清空走 `on_selection_cleared()`。

类别相关：

- `on_classes_changed(names)` 更新 session，并让 Tool 同步颜色和名称。
- `on_class_selected(cls)` 写 `current_cls`。语义分割会把不可用类别挡回去。
- `get_disabled_class_indices()` 供面板把某些类别画成不可选。
- `pred_to_true()` 把当前预测实例并进真实标注，再 `emit_change()`。

`activate_pen()` / `activate_pencil()` 切换钢笔和铅笔。铅笔不可用时返回 `False` 并由 VM 弹窗，不静默返回。切到禁止模式会先退出铅笔。

## Tool

`ui/widgets/canvas/tool_base.py` 的 `BaseTool` 只定义接口。`tools/annotation_tool.py` 的 `AnnotationTool` 才是 `QObject`：持有真实 / 预测 `AnnotationInstances`、当前图像、命中检测、绘制、鼠标键盘、右键菜单、撤销栈。

子类必须实现 `_draw_task` 和 `hit_test`，按任务覆写增删和几何。工厂在 `tools/registry.py`，由 **View** 调用，VM 不 import 子类：

| 任务 | Tool |
|---|---|
| `detect` | `DetectTool` |
| `segment`、`yoloe` | `SegmentTool` |
| `semantic` | `SemanticTool` |
| `obb` | `ObbTool` |
| `pose` | `KeypointTool` |
| `classify` | `ClassifyTool` |
| 未知任务 | 回退 `DetectTool` |

`yoloe` 与实例分割共用 `SegmentTool`。快速选区只挂在 detect / segment / semantic 上，OBB 和 pose 不挂。

标注几何的数据结构在 `openly/share/datamodel/`，不在本模块。Tool 改完实例后 `emit_change()`，最终变成 VM 的 `label_changed`。

## 插件

`tools/plugins/base.py` 的 `AnnotationPlugin` 挂在宿主 Tool 上，`plugin_id` 为 `levels` / `fast_select` / `pencil`。VM 用 `tool.has_plugin(plugin_id)` 判断能力。插件只放状态和交互，对话框在 `views/dialogs/`。

| 插件 | 对话框 | 算法 |
|---|---|---|
| `pencil` | `PencilSetDialog` | `PencilService`：多边形与 BGR 掩膜互转、笔刷 |
| `fast_select` | `FastSelectDialog` | `FastSelectService`：矩形阈值 / 漫水；可再调 `SamPrelabelService` |
| `levels` | `LevelsDialog` | `LevelsService`：色阶 LUT，默认 `(0, 1.0, 255, 0, 255)` |

`SamPrelabelService` 用框或点提示跑 SAM2，权重固定为仓库根 `weights/sam2_hiera_small.pt`。同一张图只编码一次。它不在 `services/__init__.py` 的默认导出里，由快速选区按需引用。

## View

`AnnotationPanel` 是嵌入主窗口的 `QWidget`：工具栏 + `AnnotationCanvas` + 类别列表（`EditableListWidget`）。布局来自 `annotation_panelQT.ui`。

面板自己的信号只有三个，给 Shell 用：`status_message`、`next_image_requested`、`last_image_requested`。方向键切图不进数据集 VM，由 Shell 接到 `DatasetView.select_next_image` / `select_previous_image`。

快捷键集中在 `contracts/shortcuts.py` 的 `ANNOTATION_SHORTCUTS`，面板统一注册。当前有：Ctrl+Z 撤销、Ctrl+Y / Ctrl+Shift+Z 重做、Esc 禁止、E 编辑、W 新增、P 钢笔、B 铅笔、Ctrl+T 预测转真实、左右方向键切图。

画布本身在 `openly/ui/widgets/canvas/canvas.py`，只负责图像、缩放和平移。实例绘制在 Tool 的 `draw()`。`paintEvent` 里异常会被 Qt 吃掉，画布已经用 `LOGGER.exception` 兜底。

## 和其他模块的边界

- 保存标签：`label_changed` → 数据集 `save_label`。标注模块不写标签文件。
- 类别名单的来源是数据集。标注侧只消费 `classes_changed`。
- 当前图像由数据集 `selection_changed` 推过来，payload 里已带真实标注和预测标注。
- 训练结果不进标注 VM。预测写在实验库，数据集查询时带出来，再随选中图像交给标注。

改画法去 `tools/<task>_tool.py`。改模式、撤销、类别校验去 VM 和 `AnnotationSession`。改笔刷、选区、色阶算法去 `services/`，对话框只做参数控件。
