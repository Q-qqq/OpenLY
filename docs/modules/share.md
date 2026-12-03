# 共享层

`openly/share/` 放跨模块都会用到的路径、日志、枚举、标注数据结构和文件读写。业务模块可以依赖 share，share 不依赖某个业务模块。

总览见 [项目架构](../architecture.md)。日志写法见 [日志与反馈](../logging.md)。

## 导入即生效的东西

`import openly.share` 时：

- `ROOT`：`share/__init__.py` 向上两级。源码运行是仓库根，打包后是 `_internal`。
- `__version__`：只在 `share/version.py` 改。
- `IMG_FORMATS`：允许的图像后缀集合。
- `LOGGER`、`setup_logging`、`enable_error_popups`、`signal_log_handler`：见 `logging_.py`。日志文件 `ROOT/logs/app_YYYY-MM-DD.log`。
- `_run_in_thread`：把阻塞函数丢进 asyncio 默认线程池，返回可 await 的 Future。数据集和训练的读盘用它。

`from openly.share import LOGGER` 是项目里唯一的日志入口。

## 路径

`Pathes` 单例 `PATHES`。先 `set_project_dir`，再 `set_experiment_dir`（绝对路径，或相对于项目的实验名）。各模块用 getter，不自己拼 `data/dataset/...`。

项目级：`get_data_dir`、`get_database_path`（`data/data.db`）、`get_dataset_dir`、`get_thumbnails_dir`、`get_yoloe_prompts_path`、`get_train_images_dir`、`get_val_images_dir`、`get_data_yaml_path`、`get_dataset_yaml_path`。

实验级：`get_experiments_root`、`get_experiment_dir`、`get_experiment_settings_path`（`SETTINGS.json` 这个文件名，实验模块用 YAML 读写）、`get_weights_dir`、`get_cfgs_dir`、`get_params_path(group)`、`get_predictions_db_path`、以及 `metrics/` 下的 loss、曲线、摘要、混淆矩阵图像列表。

实验切换进行中如果提前改 `PATHES`，训练和数据集会写到错误目录。切换锁在实验 VM，Shell 在重载完成前不放开。

## 枚举

`enums/tasks.py`：

| `TaskType` | 值 | 界面名 |
|---|---|---|
| `DETECT` | `detect` | 目标检测 |
| `SEGMENT` | `segment` | 实例分割 |
| `YOLOE` | `yoloe` | YOLOE 开放词汇分割 |
| `SEMANTIC` | `semantic` | 语义分割 |
| `CLASSIFY` | `classify` | 图像分类 |
| `OBB` | `obb` | 旋转框检测 |
| `POSE` | `pose` | 关键点检测 |

`KEYPOINTS` 与 `POSE` 同值，是旧名字。`TASK_ALIASES` 把 `v5detect`、`v5segment`、`keypoints`、`keypoint` 收成规范名。`canonical_task()` 给标注 Tool、数据集任务模型和训练器共用。`task_display_name()` 给界面。`parse_task_type()` 失败时回退 `DETECT`。

`enums/models.py` 的 `ModelType` 目前只有 `YOLO = "yolo"`。

## 标注数据结构

`datamodel/AnnotationInstances.py` 是一张图上的标注容器，里面按任务装：

| 类型 | 文件 | 单个 / 集合 |
|---|---|---|
| 水平框 | `LYBox.py` | `Box` / `Bboxes` |
| 多边形 | `LYSegment.py` | `Segment` / `Segments` |
| 旋转框 | `LYOBB.py` | `OBB` / `OBBS`（`OBB` 继承 `Segment`） |
| 关键点 | `LYKeyPoint.py` | `KeyPoint` / `KeyPoints` |
| 分类 | `LyClassify.py` | `LyClassify` |

标注 Tool、数据集读写、训练预测回写都用这一套，不要在模块里再定义平行的框结构。文件里仍有 `Optional` / `List` 等旧注解，新代码用 `|` 语法，不必顺手重写整个文件。

## 文件 IO

`file_io/` 每个函数按路径加线程锁。业务代码用这些函数，而不是散落的 `open()`。

| 函数 | 文件 |
|---|---|
| `read_json` / `write_json` | `json_io.py`（枚举可编码） |
| `read_yaml` / `write_yaml` | `yaml_io.py` |
| `read_csv` / `write_csv` / `write_csv_all` | `csv_io.py` |
| `write_txt` / `write_empty_txt` | `txt_io.py` |
| `read_image_size` / `fast_copy` | `image_io.py` |
| `move_file` / `move_file_to` | `move_io.py`（跨卷时复制再删除） |

这些调用都要放在 try/except 里，`except` 用 `LOGGER.exception`。

## ops

| 模块 | 内容 |
|---|---|
| `ops/geometry.py` | `xywh` / `xyxy` / 旋转框四点、轮廓转框 |
| `ops/labels.py` | 图像路径转标签路径、读 YOLO txt、格式化行、读图像清单 txt |
| `ops/paths.py` | `increment_path`，实验重名时加后缀 |
| `ops/dataset.py` | `check_class_names`、`check_det_dataset`、`check_cls_dataset` |
| `ops/modeling.py` | `attempt_load_one_weight` |
| `ops/plotting.py` | matplotlib 绘图的统一 rc 参数 |
| `ops/threading.py` | `@threaded` 装饰器 |

`NUM_THREADS` 也从 `ops/dataset.py` 导出。

## 界面语言

`i18n.py`：`install_language(code)`、`tr(context, source)`、`current_language()`、`is_english()`、`param_display_name(key, name)`、`expand_to_fit_content(widget)`。合法码 `zh_CN` / `en`。英文包在 `resources/i18n/openly_en.qm`；重建用 `python tools/build_i18n.py`。`task_display_name()` 经 `"Task"` 上下文翻译：中文是「目标检测」这类名称，英文不直译，直接用任务标识 `classify`、`detect`、`segment`、`yoloe`、`semantic`、`pose`、`obb`。参数标签英文直接用 `ParamDef.key`，中文用 `name`。日志与注释不走翻译。
