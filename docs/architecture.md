# OpenLY 项目架构

OpenLY 是基于 PySide6 和 Ultralytics 的 YOLO 标注、数据集管理与训练桌面工具。代码按 MVVM 分层，业务按模块切开，模块之间不互相持有 ViewModel 引用。

索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。改某一层的写法时再读对应规范，不要把本文当成编码细则。

目录划分、启动顺序、模块之间的信号、磁盘布局或任务类型分支变了，要在同一次改动里改本文；某个子模块的类、信号或落盘文件变了，同时改 [子模块](#子模块) 表里对应的文档。新增或删除模块时，补上或去掉该表以及 `CLAUDE.md` 的「按需阅读」链接。文档描述和代码不一致时，以代码为准并立刻改文档。

## 启动

两个入口等价，都进 `OpenLYApplication.run()`：

- `python OpenLY.py`
- `python -m openly`

启动顺序：

1. `ensure_stdio()`：无控制台打包时把 stdout/stderr 接到空设备，避免 ultralytics 进度条收尾崩溃。
2. `multiprocessing.freeze_support()`：必须在创建界面之前。打包后的 DataLoader 子进程会重入入口文件，没有这行会再开一个窗口。
3. 创建 `QApplication` 后立刻 `install_smooth_scroll`（列表和滚动区域按像素滚轮），事件循环用 `qasync.QEventLoop`。
4. `OpenLYApplication.initialize()`：先创建 `MainWindowViewModel` 并按 `AppSettings.language` 安装翻译器（`openly.share.i18n.install_language`），再创建其余 ViewModel 和 `MainWindowView`。翻译器必须在任何界面控件创建之前装好。
5. 按 `MainWindowViewModel.style` 加载 `resources/styles/*.qss`。
6. 显示主窗口，并弹出启动对话框（选已有项目或新建）。取消则直接退出。

界面源语言是中文；英文在 `resources/i18n/openly_en.qm`。用户可见字符串用 `tr` / `self.tr` / `.ui` 的 `<string>`，注释与 `LOGGER` 仍用中文。语言码与主题一样写在应用级 `SETTINGS.json`。

ViewModel 在 `openly/shell/application.py` 里创建，全部 `parent=None`：

| 对象 | 类 | 职责 |
|---|---|---|
| 主 VM | `MainWindowViewModel` | 项目打开/关闭，应用设置 |
| 标注 | `AnnotationViewModel` | 标注会话、当前 tool |
| 数据集 | `DatasetViewModel` | 图像列表、导入导出、标签读写 |
| 实验 | `ExperimentViewModel` | 实验 CRUD 与切换 |
| 训练 | `TrainingViewModel` | 训练/验证/预测/导出、指标 |
| 菜单 | `MenuToolViewModel` | 菜单动作，不持有业务数据 |

`MainWindowView` 构造时注入这些 VM，内部创建各模块 View、嵌入布局，并在 `_wire_all()` 里做唯一的跨模块连线。

## 分层

```
UI 事件 → View._on_xxx() → ViewModel.method()
ViewModel.Signal → View._on_vm_changed() → 更新控件
ViewModel → Model（纯数据 / IO，多数无 Qt）
```

| 层 | 位置 | 做什么 | 不做什么 |
|---|---|---|---|
| Shell | `openly/shell/` | 应用引导、主窗口、项目生命周期、跨模块连线 | 不写具体标注/训练算法 |
| View | 各模块 `views/` | 控件读写、信号桥接 | 不改 ViewModel 里的数据，不记业务日志 |
| ViewModel | 各模块 `viewmodels/` | 状态、校验、发 Signal；基类是 `Observable` | 不持有 widget |
| Model | 各模块 `models/` | 数据、文件、数据库 | 不 import View |
| Contract | 各模块 `contracts/`、`openly/share/datamodel/` | 标注实体、设置、参数 schema | 不持有流程 |
| Service | 个别模块 `services/` | 一块可复用的协调逻辑（如铅笔） | 不代替 Shell 做跨模块连线 |
| UI 框架 | `openly/ui/` | 无边框窗口、对话框、画布、图表、QSS | 不含业务模块 |
| 共享 | `openly/share/` | 日志、路径、枚举、文件 IO、标注数据结构 | 不依赖某个业务模块 |
| Core | `openly/core/` | `Observable`、设置基类 | 体量很小 |

`Observable`（`openly/core/observable.py`）是所有 ViewModel 的基类。`set_prop` 在值变化时写 `self._<name>` 并发 `property_changed`；状态放在 Model 上时用 `notify_prop`，只发信号不存副本。

## 目录

```
OpenLY.py                     # 启动脚本
openly/
├── shell/                    # 应用壳：application、主窗口、项目设置
├── modules/
│   ├── annotation/           # 画布标注
│   ├── datasets/             # 图像库、导入导出
│   ├── experiments/          # 实验列表
│   └── training/             # 训练 / 验证 / 预测 / 导出
├── ui/                       # 与业务无关的界面框架和控件
├── share/                    # 跨模块共享
└── core/                     # Observable 等基类
resources/                    # QSS、图标、YOLO 参数预设
installer/                    # Inno Setup 安装脚本
tools/                        # 版本信息等构建辅助
```

业务模块内部通常是 `views/`、`viewmodels/`、`models/`、`contracts/`。标注模块另有 `tools/`（按任务类型的策略）和 `services/`。

`openly/modules/training/models/yolo/ultralytics/` 是内置的 Ultralytics 源码。训练任务要改 OpenLY 自己的会话、参数和指标时，改 `training/models/` 下的 `train_model.py`、`metrics_model.py`、`training_session.py` 以及 `training/viewmodels/`，不要把业务逻辑写进 ultralytics 目录。

## 子模块

改某个包之前读对应文档。这里只保留它在整体里的位置。

| 模块 | 代码 | 文档 |
|---|---|---|
| 标注 | `openly/modules/annotation/` | [标注](modules/annotation.md) |
| 数据集 | `openly/modules/datasets/` | [数据集](modules/datasets.md) |
| 实验 | `openly/modules/experiments/` | [实验](modules/experiments.md) |
| 训练 | `openly/modules/training/` | [训练](modules/training.md) |
| 应用壳 | `openly/shell/` | [Shell](modules/shell.md) |
| 界面框架 | `openly/ui/` | [UI](modules/ui.md) |
| 路径、日志、标注结构 | `openly/share/` | [共享层](modules/share.md) |
| ViewModel 基类 | `openly/core/` | [Core](modules/core.md) |

## 一次用户操作怎么走

**打开项目**

`MainWindowViewModel.open_project()` 加载项目设置并发 `project_opened`。`MainWindowView._on_project_opened()` 按固定顺序初始化：数据集 → 标注 → 训练引擎 → 实验列表。子 VM 不互相调用，顺序由 Shell 保证。

**切换实验**

`ExperimentViewModel.experiment_selected` → `MainWindowView._on_experiment_changed()`。Shell 并行调用数据集和训练 VM 的 `on_experiment_loaded()`，结束后 `end_switch()` 解除切换锁。

**改一条标注**

画布 Tool 改 `AnnotationInstances` → `AnnotationViewModel.label_changed` → `DatasetViewModel.save_label()`。类别列表变化走另一条线：`DatasetViewModel.classes_changed` → `AnnotationViewModel.on_classes_changed()`。

**训练回写图像指标**

`TrainingViewModel.image_metrics_updated` → `DatasetViewModel.on_image_metrics_updated()`。预测完成走 `predicted_images_updated` → `on_predicted_images_updated()`。训练等级变化不由训练模块自己写实验文件，而是 `level_changed` → Shell `_on_training_level_changed()` → `ExperimentViewModel.save_exp_settings()`。

跨模块连线的允许和禁止见 [跨模块交互](cross-module.md)。

## 路径

运行中的项目路径和实验路径集中在 `PATHES`（`openly/share/Pathes.py`）。模块用它的 getter，不自己拼 `project/data/...`。

项目打开后磁盘上大致是：

```
<project>/
├── data/
│   ├── data.db                      # 图像索引
│   ├── thumbnails/
│   ├── yoloe_prompts.json
│   └── dataset/                     # YOLO 目录布局 + data.yaml
│       └── images/{train,val}/
└── experiments/<name>/
    ├── SETTINGS.json              # 文件名带 json，内容由 write_yaml 写出
    ├── weights/
    ├── cfgs/                        # params_train.json、train_cfg.yaml 等
    ├── metrics/                     # loss CSV、val_metrics.json、混淆矩阵
    ├── predictions.db
    └── datasets/slice/
```

应用自身的日志在仓库根目录 `logs/app_YYYY-MM-DD.log`（由 `import openly.share` 配置）。`ROOT` 在源码运行时是仓库根；PyInstaller 打包后指向 `_internal`，`resources/` 随包放进去。

## 任务类型

`openly/share/enums/tasks.py` 的 `TaskType`：

| 值 | 含义 |
|---|---|
| `detect` | 目标检测 |
| `segment` | 实例分割 |
| `yoloe` | 开放词汇分割，标注格式与 segment 相同 |
| `semantic` | 语义分割 |
| `classify` | 图像分类 |
| `obb` | 旋转框 |
| `pose` | 关键点；旧名 `keypoints` 是别名 |

历史别名经 `canonical_task()` 收成规范名。界面显示用 `task_display_name()`：中文是上表含义，英文直接显示任务标识。项目创建时选定任务，数据集、标注 Tool 和训练模型都按这个字符串分支。

## 技术栈

- 界面：PySide6，设计器用 Qt Designer（`.ui` → `pyside6-uic` → `*_ui.py`）
- 异步：`qasync`，阻塞 IO 用 `openly.share._run_in_thread` 丢进默认线程池
- 视觉：OpenCV、NumPy；训练推理走内置 Ultralytics
- 持久化：SQLite、YAML、JSON、CSV。同一份数据的保存和加载格式必须一致，见 [跨模块交互](cross-module.md)
- 打包：PyInstaller（`OpenLY.spec`）+ Inno Setup（`installer/`）
