# 数据集模块

`openly/modules/datasets/` 管一个项目里的图像索引、划分、类别、标签文件、筛选，以及外部数据集的导入导出。预测指标和预测标签按实验隔离，写在实验目录的 `predictions.db`，查询时再挂到项目库上。

总览见 [项目架构](../architecture.md)。

## 目录

```
datasets/
├── contracts/          # ImageInfo、DataMutation、ConfusionMatrix
├── models/
│   ├── dataset_model.py
│   ├── image_db.py             # 项目 data.db
│   ├── experiment_pred_db.py   # 实验 predictions.db
│   ├── dataset_filter.py
│   ├── operation_journal.py
│   ├── soft_trash.py
│   ├── lru_cache.py
│   ├── task_models/            # 按任务的路径和标签格式
│   ├── importers/              # 外部数据集解析
│   └── exporters/
├── viewmodels/
└── views/                      # 列表面板、类别管理、导入、导出
```

## 图像从哪来

`ImageInfo`（`contracts/ImageInfo.py`）对应项目库 `IMAGES` 表的一行，也兼容旧的 dict 访问。

入库字段：`id`、`filename`（唯一）、`last_modified`、`width`、`height`、`classes`（类别索引串）、`train_val`（`train` / `val` / `not_train`）、`tags`、`added_date`、`tp`、`fp`、`fn`、`pred_cls`。

不入库、查询后填上的：`full_path`、`annotations`（真实标注）、`pred_annotations`（当前实验的预测）。`_extra` 留给 `confusion_matrix_*` 这类动态列。

`ImageDatabase` 是纯 Python 的 SQLite，路径 `<project>/data/data.db`，WAL，写操作有锁。旧库缺 `tp` / `fp` / `fn` / `pred_cls` 时启动时 `ALTER TABLE` 补列。

实验预测不写进项目库的权威副本。`ExperimentPredDatabase` 独占 `<exp>/predictions.db`，表 `predictions`：

| 列 | 含义 |
|---|---|
| `filename` | 主键 |
| `task` | 写出这条预测时的任务 |
| `yolo_lines` | 预测标签文本 |
| `classify` | 分类结果 |
| `pred_cls` / `tp` / `fp` / `fn` | 筛选和列表徽章用 |

`ImageDatabase.set_predictions_db_path()` 在查询时 `ATTACH` 这个库，用 `LEFT JOIN` 让实验库的 `tp/fp/fn/pred_cls` 盖过项目表里的同名列。训练模块只发信号，落库在本模块。

## DatasetModel

`DatasetModel` 是无 Qt 的总控，混入 `CancellableOperationMixin` 支持中途取消。项目打开时 `on_project_loaded(task)` 按 `TASK_MODEL_MAP` 建任务模型并打开 `data.db`。实验切换时 `on_experiment_loaded()` 改挂当前实验的预测库。

它负责：

- 按筛选条件查询图像和总数（`query_images` / `query_count` / `build_filter_query`）
- 读写真标签（`get_label`，以及 VM 侧的 `save_label`）
- 划分目录：`train` / `val` / `not_train` 对应不同图像路径（`get_split_images_dir`）
- 类别：`add_class`、`rename_class`、`reorder_class`、`insert_class`、`get_class_counts`
- 训练回写：`update_image_metrics`、`upsert_predictions`
- 批量增删图、改标签、改划分；删除走软回收区

`DatasetFilterSession` 是筛选条件的唯一数据源。VM 写入前把种类名映射成索引字符串，和库里的 `classes` / `pred_cls` 对齐。`selected_annotated` 取 `annotated` / `unannotated` / 空，用来区分有没有标过。

## 任务模型

标签目录和 yaml 格式因任务而异，差异收在 `models/task_models/`。`BaseTaskModel` 不持有数据库，库操作仍由 `DatasetModel` 协调。`YoloTaskModel` 提供 data.yaml 和类别名的公共实现。

| 任务 | 类 | 继承 |
|---|---|---|
| `detect` | `DetectTaskModel` | `YoloDetectTaskModel` |
| `segment` | `SegmentTaskModel` | `YoloDetectTaskModel` |
| `yoloe` | `YoloeTaskModel` | `SegmentTaskModel` |
| `semantic` | `SemanticTaskModel` | `SegmentTaskModel` |
| `obb` | `ObbTaskModel` | `YoloDetectTaskModel` |
| `pose` | `KeypointTaskModel` | `YoloDetectTaskModel` |
| `classify` | `ClassifyTaskModel` | `YoloTaskModel` |

注册表是 `TASK_MODEL_MAP`，别名先经 `canonical_task()`。未知任务不要在 View 里分支，补这个表和对应类。

分类的图像按类别分目录，检测类任务走 `data/dataset/images/{train,val}/` 加同名 txt。改一种任务的读写，只改对应 task model。

## 导入和导出

解析器把外部数据收成 `ParsedDataset`（`importers/types.py`），和界面、数据库无关。

| 格式 | 解析 | 写出 |
|---|---|---|
| YOLO | `YoloParser` | `YoloExporter` |
| COCO | `CocoParser` | `CocoExporter` |
| VOC | `VocParser` | `VocExporter` |
| PNG 掩码 | `PngParser` | `PngExporter` |
| HK | `HkParser` | `HkExporter` |

`ParsedDataset.task` 是从标注内容推断的任务。`importers/task_compat.py` 的 `DatasetTaskMismatchError` 在和当前项目任务不一致时抛出，导入对话框据此停下来。

yaml 里的图像清单用 `openly.share.ops.labels.get_im_files` 解析。PNG 掩码的轮廓提取在 `PngParser` 里。导入时写 YOLO 标签走任务模型的 `write_label_file`，底层是 `write_txt`。

种类映射用 `ClassAction`：`MERGE` 并进已有种类，`ADD` 追加新种类，`SKIP` 丢掉。`SplitMode`：`KEEP`（没有划分时回退 train）、`TRAIN`、`VAL`、`NOT_TRAIN`。

## 可取消的批量操作

长操作（加图、转划分、改标签、删图、删种类、导入、导出）用 `OperationJournal` 记下已完成的文件变更。数据库侧靠快照目录里的 `data.db` 和 `dataset.yaml` 恢复。

两种停止方式：

- `OperationCancelled`：用户确认撤销，ViewModel 走回滚。
- `OperationAborted`：停在当前位置，已经做完的保留。

删图和删种类先把文件移进 `<project>/data/.trash/<session>/`（`SoftTrash`）。`commit()` 才真正清掉；取消则按 manifest 移回。回收区里有文件、标签、yaml 备份和删种类前的数据库行快照。

## ViewModel 信号

`DatasetViewModel` 是 Qt 外观，包装 `DatasetModel`，阻塞 IO 用 `_run_in_thread`。

| 信号 | 含义 |
|---|---|
| `data_mutated` | 增删改之后，`ImageListModel` 按 `DataMutation` 局部更新 |
| `classes_changed` | 种类名单变了；Shell 再转给标注 VM |
| `selection_changed` | `{"true": AnnotationInstances, "pred": ...}`，标注面板据此加载 |
| `selection_cleared` | 列表空了，标注会话清空 |
| `project_loaded` / `experiment_loaded` | 一次性 UI 设置、重置指标筛选 |
| `total_count_ready` / `data_block_ready` | 分页查询结果 |
| `filter_conditions_changed` / `import_dates_changed` / `metric_totals_changed` | 筛选条刷新 |
| `reselect_requested` | 预测写回后，当前图要重新选中 |
| `busy_started` / `busy_progress` / `busy_finished` / `busy_mode_changed` | 进度窗 |

`ImageListModel` 是 `QAbstractListModel`，自己不查库。它发 `CountRequested`、`DataBlockRequested`，VM 查完再把块塞回来。缩略图和标注叠加在 delegate（`ImageListDelegate`）里画。

`LoadDatasetViewModel` 解析外部数据集，成功发 `parse_finished(ParsedDataset)`，失败发 `error_occurred`，任务对不上发 `task_mismatch`。`ExportDatasetViewModel` 管导出对话框的选项。

## View

| 类 | 形态 | 作用 |
|---|---|---|
| `DatasetView` | `QObject`，根控件经 `.widget` 嵌入主窗口 | 筛选条 + 图像列表 |
| `ClassManagerView` | `FramelessDialog` | 种类增删改排序 |
| `LoadDatasetView` | `FramelessDialog` | 选格式、映射种类、选划分 |
| `ExportDatasetView` | `FramelessDialog` | 导出 |

菜单上的「添加未训练图像 / 导入 / 导出 / 管理种类」由 Shell 从 `MenuToolViewModel` 接到本模块，数据集 View 不自己挂主菜单。

## 和其他模块的边界

- 标注保存：`AnnotationViewModel.label_changed` → `save_label`。
- 训练每张图的 TP/FP/FN：`image_metrics_updated` → `on_image_metrics_updated`。
- 预测标签：`predicted_images_updated` → `on_predicted_images_updated`，写入 `predictions.db`。
- 打开项目时 Shell 最先调 `on_project_loaded(task)` 再 `refresh()`，标注和训练依赖这份类别和图像列表。
