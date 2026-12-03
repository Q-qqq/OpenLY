# 训练模块

`openly/modules/training/` 负责一次实验上的训练、验证、预测、导出，以及损失曲线、参数表单和日志面板。真正的网络、损失和数据加载在内置的 Ultralytics 里。本模块的代码负责参数、线程、回调和把结果送回界面与数据集。

总览见 [项目架构](../architecture.md)。

## 目录

```
training/
├── contracts/
│   ├── param_schema.py           # ParamDef / ParamSchema / Level
│   ├── yolo_param_schema.py      # YOLO 全量参数定义
│   └── yolo_utils.py             # 权重解析、步长、内置模型列表
├── models/
│   ├── train_model.py            # 与框架无关的信号基类
│   ├── metrics_model.py
│   ├── training_session.py
│   ├── slice_utils.py            # SAHI 切片
│   ├── slice_results.py
│   └── yolo/
│       ├── model.py              # YoloModel 编排
│       ├── mixins/               # 参数、回调、钩子、预测 IO
│       ├── taskmodels/           # 按任务的训练器
│       └── ultralytics/          # 内置第三方源码
├── viewmodels/
└── views/                        # 训练面板、日志、参数相关对话框
```

## 类层次

```
TrainModel                        # QObject，路径 + 一套生命周期 Signal
└── YoloModel                     # train/val/predict/export，@threaded 后台跑
    ├── YoloDetect                # 含 RT-DETR 和在线切片
    ├── YoloSegment
    ├── YoloYoloe
    ├── YoloSemantic
    ├── YoloClassify
    ├── YoloKeypoints             # 任务名 pose
    └── YoloOBB
```

`YoloModel` 的四个 mixin：

| Mixin | 职责 |
|---|---|
| `YoloParamMixin` | 读写 `cfgs/params_<group>.json`，组装 ultralytics 配置 |
| `YoloCallbackMixin` | 把 epoch / batch / 指标回调转成 `TrainModel` 信号 |
| `YoloHooksMixin` | `_hook_*` 默认实现：建模型、校正 data yaml、收预测 |
| `YoloPredictIoMixin` | 预测清单、结果写回前的整理 |

任务差异放在 `taskmodels/` 里覆写 `_hook_*`，不要在 `YoloModel.train()` 里按任务名分支。`YoloDetect._hook_create_model` 遇到 RT-DETR 权重或 yaml 时改用 `RTDETR`。`slice=True` 时 `_hook_engine_overrides` 注入在线切片的 Trainer / Validator / Predictor；RT-DETR 和 YOLO 的切片后处理不能互换。

工厂是 `models/__init__.py` 的 `create_yolo_trainer(task)`，别名经 `canonical_task()`。未知任务回退 `YoloDetect`。`TrainingViewModel.on_project_loaded` 在 `ModelType.YOLO` 时调用它。当前 `ModelType` 只有 `YOLO`。

## TrainModel 信号

这些信号在 Model 上，VM 在 `connect_model()` 里转发成自己的 Qt 信号。Shell 和其他模块只连 VM，不连 `_model`。

训练：`training_started(epochs)`、`training_epoch_started`、`training_epoch_finished`、`training_batch_started`、`training_batch_finished`、`training_finished`、`training_interrupted(msg)`、`training_loss_updated`。

验证：`val_started`、`val_batch_started`、`val_batch_finished`、`val_finished(dict)`、`val_interrupted`、`validation_loss_updated`。

预测：`predict_started`、`predict_image_started`、`predict_image_finished`、`predict_finished`、`predict_interrupted`。

导出：`export_started`、`export_finished(dict)`、`export_interrupted`。

每张图指标：`image_metrics_updated(dict)`，键是文件名，值含 `tp` / `fp` / `fn`。

进度条用的多个整数被收成一个 `dict` 再发出（`progress_updated`），避免 PySide6 同类型多参数互相覆盖。同样，`metrics_init_requested` 是单个 dict：`train_loss`、`val_loss`、曲线 `metrics`、摘要 `summary`。

## ViewModel 对外信号

| 信号 | 去向 |
|---|---|
| `busy_changed(bool)` | Shell → 实验 VM 锁定切换 |
| `level_changed(str)` | Shell → 写实验设置 |
| `task_changed(str)` | 训练面板按任务显隐曲线按钮 |
| `image_metrics_updated(dict)` | 数据集写入指标列 |
| `predicted_images_updated(dict)` | 数据集写入 `predictions.db` |
| `training_active` / `val_active` / `predict_active` | 按钮在「开始」和「停止」之间切换 |
| `log_message(level, message)` | 日志面板 |
| `metrics_updated` / `training_loss_updated` / `validation_loss_updated` | 曲线 |

`TrainingRunSession` 保存这次运行的 epoch、batch 数和剩余时间。`task` 和 `level` 跨运行保留，`reset_run()` 只清运行态。

`on_experiment_loaded(level)` 在线程池里读 CSV/JSON，回到主线程再发 `metrics_init_requested`。实验还没就绪时 `_model` 为空，方法打 warning 并返回。

`interrupt()` 从 VM 转到 `YoloModel.interrupt()`，用来停训练、验证、预测。

## 参数

`ParamSchema` / `ParamDef` 描述一个参数的显示名、默认值、等级、适用操作（train / val / predict / export）和分组。`YOLOParamSchema` 把 YOLO 参数做成类属性，`get(key)` 按属性名取。`level_params` 和 `section_params` 从 `min_level`、`operations`、`section` 自动聚合。

经验等级是「初学 / 熟练 / 专业」这一类字符串，存在实验设置的 `level` 里。等级变了只发 `level_changed`，持久化在实验模块。

预设 JSON 在 `resources/cfg/yolo/`，分 `functional`、`hybrid`、`augment`、`speed`。对话框里的预设套用走 `ParamSchemaViewModel`：

| 信号 | 作用 |
|---|---|
| `level_changed` | 等级变化，继续往上送到训练 VM |
| `params_rebuild` | 整表按当前等级和操作组重建 |
| `widget_set_value` / `widget_refresh_items` / `widget_set_editable` | 改某一个控件 |
| `warning_requested` / `error_occurred` | 校验失败 |

参数文件是 `<exp>/cfgs/params_<group>.json`，内容为 `{"values": {参数名: 值}}`。保存和加载都用这层包裹。新建实验时实验模块会先写一份 `params_train.json`。

`yolo_utils.py` 负责：内置权重列表、实验目录里的 checkpoint、pt 文件的任务种类、`imgsz` 按 stride 取整、导出文件名清理。模型 yaml 在 `ultralytics/cfg/models/`。

## 指标文件

`MetricsModel` 无 Qt，由 `TrainModel` 持有。

| 文件 | 内容 | 写法 |
|---|---|---|
| `metrics/train_loss.csv` | 每 epoch 训练损失 | 追加一行 |
| `metrics/val_loss.csv` | 每 epoch 验证损失 | 追加一行 |
| `metrics/val_curve.csv` | mAP / precision / recall / accuracy / miou / 过杀率 / 漏检率 | 整文件重写 |
| `metrics/val_metrics.json` | 只留最后 epoch、train、val 三条摘要 | 整文件重写 |
| `metrics/Confusion_Matrix_Imfiles.yaml` | 混淆矩阵对应的图像列表 | 训练过程写入 |

混淆矩阵本体主要留在内存，随摘要条目持久化。界面上的矩阵用 `openly/ui/widgets/labels/confusion_matrix_label.py` 画。

## 预测和切片

预测可以针对数据集清单或用户选的路径。`_predict_manifest` 决定传给 ultralytics 的 source。结果整理成数据集能收的记录后，经 VM 的 `predicted_images_updated` 交出去，训练模块不打开 `predictions.db`。

切片相关参数 `slice`、`slice_w`、`slice_h`、重叠率、`bg_scale`、`slice_conf` 等不进 ultralytics 的 `get_cfg`，`YoloModel` 先从配置里摘出来，再用 `slice_args_scope` 注入。切片数据集 yaml 在 `<exp>/datasets/slice/dataset.yaml`。

`YoloePromptViewModel` 管 YOLOE 的视觉提示：列出数据集图像和真实标注，已存提示在 `<project>/data/yoloe_prompts.json`。

## View

`TrainView` 嵌在主窗口右侧，内含损失曲线（`openly/ui/charts/plot_widget.py`）、操作按钮和日志。`TrainLogWidget` 接 `log_message`。`LogDetailDialog` 看单条日志全文。参数对话框由 schema VM 驱动，不在 `TrainModel` 里弹出，`TrainingViewModel` 也不 import View。

日志面板同时听 `signal_log_handler`，因此 ultralytics 打到 `openly.share` 的日志能出现在界面上。训练开始前 `enable_tqdm_capture()`，结束 `disable_tqdm_capture()`，进度条文字进日志而不是写一个已经是 `None` 的 stdout。

## Ultralytics 目录

`models/yolo/ultralytics/` 是随仓库带上的 Ultralytics 源码（模型、损失、导出后端、tracker、SAM）。OpenLY 的任务行为通过钩子和回调加在外面。

改参数有哪些、曲线怎么存、预测结果怎么交回数据集，改 `contracts/`、`mixins/`、`taskmodels/`、`viewmodels/`。改网络结构或损失公式才进 `ultralytics/`。
