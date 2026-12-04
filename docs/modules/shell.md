# Shell

`openly/shell/` 是应用壳：创建 Qt 应用、持有全部 ViewModel、摆主窗口、做唯一的跨模块连线。业务规则在各模块里，Shell 只编排顺序和把信号接到该接的方法上。

总览见 [项目架构](../architecture.md)。连线细则见 [跨模块交互](../cross-module.md)。

## 目录

```
shell/
├── application.py              # OpenLYApplication
├── contracts/
│   ├── app_settings.py         # 应用级 SETTINGS.json
│   └── project_settings.py     # 项目级 SETTINGS.json、ProjectEntry
├── models/project_model.py     # SettingsModel
├── viewmodels/
│   ├── main_window_vm.py
│   └── menu_vm.py
└── views/
    ├── main_window_view.py     # _wire_all、_on_project_opened
    ├── workspaceQT.ui
    ├── start_dialog.py
    └── project_delegate.py
```

## 启动

`OpenLYApplication.run()`（`python OpenLY.py` 和 `python -m openly` 都进这里）：

1. `QApplication`，图标 `resources/images/logo.png`，然后 `install_smooth_scroll`（见 [UI 框架](ui.md)）。
2. `qasync.QEventLoop` 设成当前 asyncio 循环。
3. `initialize()`：创建 `MainWindowViewModel` 后立刻 `install_language`，再创建其余 VM 和 `MainWindowView`。VM 的 parent 是 `None`。
4. `enable_error_popups()`，ERROR 及以上可以弹窗。
5. 按 `MainWindowViewModel.style` 加载 QSS。文件缺失则保持默认样式。
6. `show()` 打开主窗口和启动对话框。用户取消且窗口已不可见时直接返回 0，不进事件循环。

`initialize()` 里的构造顺序：`MainWindowViewModel` → 安装语言 → 标注 / 数据集 / 实验 / 训练四个 VM → `MenuToolViewModel(style, language)` → `MainWindowView(...)`。

## 应用设置和项目设置

`AppSettings` 存在仓库根（打包后是 `ROOT`）的 `SETTINGS.json`，由 `SettingsModel.save_app_settings()` 用 `write_json` 写入。字段：`version`、`projects`、`current_project`、`default_dir`、`default_file`、`style`（`technology` 或 `cute`）、`language`（`zh_CN` 或 `en`）。

`ProjectSettings` 存在 `<project>/SETTINGS.json`，同样是 JSON。字段：`name`（存的是项目根目录全路径）、`time`、`save_time`、`task`（`TaskType`）、`model`（`ModelType`）。加载时只套用已声明字段，`task` / `model` 字符串转成枚举。文件不存在就写一份默认值。

`ProjectEntry` 是启动对话框列表的一行：路径、磁盘上是否还在、任务类型。失效路径仍留在 `projects` 里，界面用 `exists` 区分。

`SettingsModel` 无 Qt，负责：从磁盘加载应用设置、创建项目目录和初始 `SETTINGS.json`、打开项目、从列表移除项目。创建项目时记下任务类型，后面数据集、标注 Tool、训练器都读这个字符串。

`MainWindowViewModel` 只做项目生命周期，不持有子 VM：

| 信号 | 何时 |
|---|---|
| `project_opened(ProjectSettings)` | `open_project` 成功 |
| `project_closed` | 关闭项目 |
| `start_dialog_requested` | 要求再显示启动对话框 |

主题变更走 `on_style_changed`：写入 `AppSettings.style` 并保存。QSS 的重新加载由菜单信号接到这里之后的界面逻辑完成。

语言变更走 `on_language_changed`：调用 `install_language`、写入 `AppSettings.language` 并保存，再发 `language_changed`。主菜单栏在「管理」右侧是「Language」菜单，子项可勾选「English」「Simple Chinese」（文案固定不互译）。`MenuToolViewModel.language_changed` → `MainWindowViewModel.on_language_changed` → `MainWindowView.retranslate()`（菜单与各面板动态文案）。

## 主窗口

`MainWindowView` 继承 `openly/ui/framework/base_window.py` 的 `MainWindow`（无边框）。`workspaceQT.ui` 提供分割条和四个空位，代码再把模块 View 填进去：

- 左上：`ExperimentView`
- 左中：`AnnotationPanel`
- 左下：`DatasetView.widget`
- 右侧通高：`TrainView`

初始比例大约是左侧 76%、训练面板 24%。左侧再上下分实验+标注和图像列表。全局 `Train_progressbar` 隐藏，进度在训练面板内部。

`build_menubar()` 在 `_wire_all()` 之后。视图菜单里的面板显隐要等菜单项创建完再接。

## 打开项目和切换实验

`project_opened` 接到 `_on_project_opened`，顺序固定：

1. `DatasetViewModel.on_project_loaded(task)` 然后 `refresh()`
2. `AnnotationViewModel.on_project_loaded(task)`
3. `TrainingViewModel.on_project_loaded(task)`
4. `ExperimentViewModel.on_project_loaded(项目路径, task)`

同时用项目目录名更新窗口标题。

`experiment_selected` 接到异步槽 `_on_experiment_changed`：并行 `dataset_vm.on_experiment_loaded()` 和 `training_vm.on_experiment_loaded(level)`，`finally` 里 `experiment_vm.end_switch()`。

`training_vm.level_changed` → `_on_training_level_changed` → 改 `exp_settings.level` 并 `save_exp_settings()`。

`training_vm.busy_changed` → `experiment_vm.set_ops_locked`。

## 菜单

`MenuToolViewModel` 不持有业务数据，把菜单动作收成信号，由 `_wire_all` 转发：

| 信号 | 接到 |
|---|---|
| `show_start_requested` | `show_start_dialog` |
| `exit_requested` | 关闭主窗口 |
| `style_changed` | `main_vm.on_style_changed` |
| `language_changed` | `main_vm.on_language_changed` |
| `view_panel_toggled(key, visible)` | `_on_view_panel_toggled` |
| `add_not_train_requested` | `dataset_vm.add_images` |
| `load_dataset_requested` | 打开导入对话框 |
| `export_dataset_requested` | 打开导出对话框 |
| `manage_classes_requested` | 打开种类管理 |
| `open_experiment_requested` | 打开实验 |

启动对话框是 `StartDialog`（`startQT.ui`），列出 `project_entries`，用 `ProjectDelegate` 画每一行。创建项目的任务下拉框显示 `task_display_name()`（中文名称，英文为任务标识），写入项目的仍是 `classify` / `detect` 等标识。取消且 `quit_on_reject=True` 时关掉主窗口。

## 改 Shell 时

新增一种跨模块反应：在发出方的 VM 上加信号，在 `_wire_all` 里接。需要顺序、锁或写另一个模块的文件时，写成 `_on_xxx`，不要让模块 A 的 Model 去写模块 B 的文件。

主窗口布局改 `workspaceQT.ui` 后要重新跑 `pyside6-uic`。四个模块面板的内部布局留在各自的 View 里。
