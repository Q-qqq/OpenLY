OpenLY 项目规范的一部分。索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。

## 命名规范

### 类命名

| 层 | 命名规则 | 基类 | 示例 |
| --- | --- | --- | --- |
| **View** | `XxxView` | `FramelessDialog`（对话框）/ `QWidget`（嵌入面板）/ `QObject`（容器） | `StartView`, `AnnotationPanel`, `ClassesView` |
| **ViewModel** | `XxxViewModel`（完整拼写，不缩写） | `Observable`（即 `QObject` 子类） | `StartViewModel`, `DatasetViewModel`, `PainterViewModel` |
| **Model** | `XxxModel` | 纯 Python 类（无 Qt 依赖），常用 `@dataclass` | `DatasetModel`, `ProjectSettings`, `AppSettings` |
| **Service** | `XxxService` | `QObject` | `DatasetService`, `ProjectService`, `TrainingService` |
| **Contract/Entity** | 描述性名词，标注类型用 `LY` 前缀 | `object` 或 `@dataclass` | `LYBox`, `LYSegment`, `AnnotationInstances` |
| **Tool（策略模式）** | `XxxTool` | `AnnotationTool` | `DetectTool`, `SegmentTool`, `KeypointTool` |
| **UI 框架** | 描述性名词 | `QWidget` / `QDialog` 等 | `MainWindow`, `FramelessDialog`, `AnnotationCanvas` |
| **Enum** | 类名 PascalCase，成员 `UPPER_CASE` | `Enum` | `TaskType.DETECT`, `TaskType.SEGMENT` |

### 各层文件命名

| 层 | 格式 | 示例 |
| --- | --- | --- |
| View | `xxx_view.py` | `start_view.py`, `args_config_view.py`, `annotation_panel.py` |
| ViewModel | `xxx_vm.py` | `start_vm.py`, `dataset_vm.py`, `painter_vm.py` |
| Model | `xxx_model.py` | `dataset_model.py`, `project_model.py` |
| Service | `xxx_service.py` | `dataset_service.py`, `training_service.py` |
| Contract | `LYXxx.py` 或描述性名称 | `LYBox.py`, `AnnotationInstances.py` |
| Tool | `xxx_tool.py` | `detect_tool.py`, `segment_tool.py`, `annotation_tool.py` |
| Qt Designer UI | `<name>QT.ui` | `fast_selectQT.ui`, `startQT.ui` |
| 编译产物 | `<name>QT_ui.py`（勿手动编辑） | `fast_selectQT_ui.py`, `startQT_ui.py` |
| Widget | `xxx_label.py` / `xxx_widget.py` | `image_label.py`, `detect_label.py`, `plot_widget.py` |
| Core | 描述性名称 | `constants.py`, `settings.py`, `observable.py` |
| Share | 描述性名称（与 stdlib 冲突时加 `_` 后缀） | `logging_.py`, `Pathes.py` |

> **注意**: View 的 `<name>` 部分可能使用下划线变体（如 `fastselect_view.py` ↔ `fast_selectQT.ui`），以 Qt Designer 中的命名为准。

### 方法命名

| 类别 | 命名规则 | 示例 |
|---|---|---|
| **公开方法** | `snake_case`，动词-宾语 | `add_project()`, `validate_project()`, `load_schema()`, `get_values()` |
| **私有方法** | `_snake_case` | `_connect()`, `_sync_from_vm()`, `_populate_projects()` |
| **信号槽** | `_on_xxx()` / `_on_xxx_changed()` | `_on_browse()`, `_on_create()`, `_on_ok()`, `_on_train_start()` |
| **UI 初始化** | `_setup_ui()` / `_init_window()` | |
| **信号连接** | `_connect()` / `_connect_signals()` | |
| **VM→View 绑定** | `_wire()` / `_wire_xxx()` | `_wire_painter()` |
| **数据同步** | `_sync_from_vm()` / `_sync_xxx()` | `_sync_show_states()` |
| **重建 UI** | `_rebuild()` / `_refresh()` | |
| **方向性绑定回调** | `_from_vm()` / `_from_widget()` | |
| **静态工具方法** | `@staticmethod` + `snake_case` | `parse_value()`, `get_available_models()`, `load_model()` |
| **类工厂方法** | `@classmethod` + `snake_case` | `AnnotationInstances.concatenate()`, `Bboxes.concatenate()` |

### 变量命名

| 类别 | 命名规则 | 示例 |
|---|---|---|
| **私有实例变量** | `self._xxx` | `self._model`, `self._bindings`, `self._coco_path`, `self._tool` |
| **ViewModel 引用（View 中）** | `self.vm`（公开） | `self.vm.project_paths` |
| **Qt Designer UI 对象** | `self.ui`（公开） | `self.ui.Start_pb`, `self.ui.Proj_dir_le` |
| **Settings 对象** | `self.xxx_settings` | `self.app_settings`, `self.proj_settings`, `self.exp_settings` |
| **Settings Repository** | `self.settings_repo` | |
| **BindingGroup** | `self._bindings` | |
| **根 Widget（嵌入 View）** | `self._widget` | 通过 `@property widget` 暴露 |
| **局部变量** | `snake_case` | `img_infos`, `label_file`, `data_path` |
| **常量** | `UPPER_CASE` | `TOOL_MAP`, `DEFAULT_CONFIG` |

### Signal 命名

| 层级 | 命名规则 | 示例 |
|---|---|---|
| **ViewModel** | `snake_case`，描述状态变化 | `property_changed`, `conversion_started`, `error_occurred`, `progress_updated` |
| **View** | `snake_case`，描述用户意图 | `status_message`, `class_selected`, `experiment_selected`, `next_image_requested` |
| **Model（回调风格）** | `PascalCase` + `_Signal` 后缀（兼容旧代码） | `Add_Images_Signal`, `Next_Image_Signal` |

### Qt Designer 控件命名

控件在 Qt Designer 中以 **后缀** 标识类型：

| 后缀 | 控件类型 | 示例 |
|---|---|---|
| `_pb` | QPushButton | `Start_pb`, `Min_pb`, `Browse_pb` |
| `_l` | QLabel | `Logo_l`, `Status_l` |
| `_le` | QLineEdit | `Proj_dir_le`, `Name_le` |
| `_cb` | QCheckBox / QComboBox | `UseGPU_cb`, `Model_cb` |
| `_lw` | QListWidget | `Projects_lw` |
| `_gb` | QGroupBox | `Params_gb`, `Config_gb` |
| `_f` | QFrame | `Head_f`, `Content_f` |

---
