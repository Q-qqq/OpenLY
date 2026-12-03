# 实验模块

`openly/modules/experiments/` 管一个项目下的多次训练配置。一个实验是 `<project>/experiments/<name>/` 目录，里面有设置、权重、参数、指标和该次实验的预测库。模块只做目录 CRUD 和当前实验切换，不跑训练。

总览见 [项目架构](../architecture.md)。

## 目录

```
experiments/
├── contracts/experiment_settings.py
├── models/experiment_model.py
├── viewmodels/experiment_vm.py
├── viewmodels/experiment_list_vm.py
└── views/                      # experimentQT.ui、列表 delegate
```

## ExperimentSettings

字段：`name`、`version`、`time`、`save_time`、`description`（默认「暂无描述」）、`level`（默认「初学」）。

`level` 是训练参数对话框的经验等级。训练侧改等级后发 `level_changed`，由 Shell 写到这份设置再调用 `save_exp_settings()`。训练模块自己不改实验文件。

路径用 `path_for(proj_root)` 算，设置对象不持有项目引用。运行期全局路径以 `PATHES.set_experiment_dir()` 为准，切换成功后才更新。

## 磁盘

```
<project>/experiments/
├── order.json                         # 列表顺序，不是字母序
└── <name>/
    ├── SETTINGS.json                  # 见下方格式说明
    ├── weights/
    ├── cfgs/params_<group>.json       # train / val / predict / export
    ├── cfgs/train_cfg.yaml
    ├── metrics/                       # 由训练模块写
    └── predictions.db                 # 由数据集模块写
```

`SETTINGS.json` 这个名字来自 `PATHES.get_experiment_settings_path()`。`ExperimentModel` 用 `read_yaml` / `write_yaml` 读写它，内容是 YAML 映射，不是 `json.dumps`。项目根上的 `<project>/SETTINGS.json` 才是 JSON，两者不要混用同一套读写函数。

加载时目录名覆盖文件里的 `name`。复制实验后文件内名字可能过期，列表高亮以目录名为准。

新建实验时 `ExperimentModel._write_default_params()` 按当前项目任务调用 `YOLOParamSchema.default_values_for_task()`，写成 `cfgs/params_train.json`，格式是 `{"values": {...}}`。写失败不删除已建好的实验目录，训练模块缺文件时会再生成同一套默认值。新建只落盘，不把 `PATHES` 切过去；真正切换靠 `switch_experiment()`。

`order.json` 记名称顺序。扫描磁盘得到的新目录会补到列表末尾。拖拽排序走 `reorder_experiments()`。

## Model

`ExperimentModel` 无 Qt。`on_project_loaded(project_path, task)` 绑定项目、记住任务、扫描实验目录。

| 方法 | 行为 |
|---|---|
| `add_experiment` | 空名字则自动递增。返回新名字，失败返回空字符串 |
| `remove_experiment` | 删目录。不能删当前正在打开的实验 |
| `rename_experiment` | 改目录名并回写设置里的 name |
| `copy_experiment` | 复制目录 |
| `switch_experiment` | 加载设置并更新 `PATHES` |
| `reorder_experiments` | 按给定名字列表重写 `order.json` |
| `save_settings` | 把当前 `ExperimentSettings` 写回 YAML |

## ViewModel

`ExperimentViewModel` 把 CRUD 委托给 Model，完成后发专用信号，让列表做局部更新而不是每次全量刷新：

| 信号 | 参数 |
|---|---|
| `experiments_refresh` | 无，项目打开后全量刷新 |
| `experiment_added` | `name` |
| `experiment_removed` | `name` |
| `experiment_renamed` | `old_name, new_name` |
| `experiment_copied` | `new_name` |
| `experiment_selected` | `ExperimentSettings`，此时 `PATHES` 已指向新实验 |

两把锁：

- `_ops_locked`：训练 / 验证 / 预测 / 导出进行中。Shell 把 `TrainingViewModel.busy_changed` 接到 `set_ops_locked`。锁上后拒绝切换，避免全局路径被切走后写错实验。
- `_switch_locked`：一次切换发出后，数据集和训练还在异步重载。Shell 的 `_on_experiment_changed` 在 `finally` 里调用 `end_switch()`。锁住期间忽略连点。

`experiment_selected` 的参数是一个 `ExperimentSettings`。按项目规范，Signal 参数里同一种 Python 类型只能出现一次，这里符合。

## View

`ExperimentView` 是 `QObject`，根控件经 `.widget` 嵌进主窗口左上。`ExperimentListModel` 是 `QAbstractListModel`，双击改名发 `rename_requested(old, new)`，拖拽发 `reorder_requested(names)`。行绘制在 `ExperimentDelegate`。

## 和其他模块的边界

切换之后的重载不在本模块里做。Shell 收到 `experiment_selected` 后并行调用：

- `DatasetViewModel.on_experiment_loaded()`：改挂 `predictions.db`，刷新列表
- `TrainingViewModel.on_experiment_loaded(level=exp_settings.level)`：读该实验的指标和参数等级

打开项目时，实验列表在数据集、标注、训练引擎之后初始化（`on_project_loaded(proj_settings.name, task)`）。
