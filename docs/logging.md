OpenLY 项目规范的一部分。索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。

## 日志记录规范

### 统一 Logger

项目使用 `openly.share` 模块中预配置的 `LOGGER` 作为唯一日志入口：

```python
from openly.share import LOGGER
```

**禁止** 在项目代码中使用以下来源的 logger：

- ~~`logging.getLogger(__name__)`~~（分散的 logger 无法接入 SignalLogHandler）
- ~~`print()`~~（调试输出不应提交）

### LOGGER 配置

`import openly.share` 时自动完成以下配置（参见 [share/logging_.py](openly/share/logging_.py)）：

| 组件 | 说明 |
|---|---|
| `LOGGER` | `LYLogger` 实例（logger 名 `"openly.share"`），支持 ``show_popups`` 参数 |
| `FileHandler` | 按日期写入 `ROOT/logs/app_YYYY-MM-DD.log` |
| `SignalLogHandler` | 将日志转换为 Qt 信号 `log_emitted(level, message, timestamp, show_popups)`，桥接到 UI |
| `enable_error_popups()` | 启用后 ERROR/CRITICAL 自动弹窗，show_popups 参数可逐条覆盖 |
| `ultralytics` 桥接 | `ultralytics` logger 的消息也路由到同一个 `SignalLogHandler` |

如需自定义日志路径或级别，调用：

```python
from openly.share import setup_logging
setup_logging("/custom/path.log", level=logging.DEBUG)
```

### 日志级别使用

| 级别 | 使用场景 | 典型示例 | 弹窗行为 |
|---|---|---|---|
| `LOGGER.debug()` | 开发调试信息（默认不写入文件） | 变量值、中间计算结果、缓存命中/未命中 | 不弹窗 |
| `LOGGER.info()` | 关键流程节点、状态变更、用户操作完成 | 项目创建成功、数据加载完成、训练开始/结束、实验切换 | 关键节点传 `show_popups=True`，后台记录不传 |
| `LOGGER.warning()` | 可恢复异常、配置回退、数据异常但可继续 | 文件缺失跳过、yaml 无效用默认值、校验不通过但降级处理 | 需用户决策时传 `show_popups=True`，后台记录不传 |
| `LOGGER.error()` | 操作失败但程序可继续 | 数据库写入失败、文件解析错误 | **必须弹窗**（自动） |
| `LOGGER.exception()` | **在 `except` 块中使用**，自动附带 traceback | 文件 I/O 异常、数据库操作异常 | **必须弹窗**（自动） |

### show_popups 参数

`LOGGER` 是 `LYLogger` 实例，info / warning / error / exception / critical 方法均支持
``show_popups`` 关键字参数，用于逐条控制是否弹窗：

```python
# ERROR 及以上自动弹窗（默认行为，无需传参）
LOGGER.exception(f"保存标签失败 file={filename}")  # 在 except 块中使用，自动附带 traceback

# 禁止弹窗（仅记录日志，用户不被打扰）
LOGGER.error(f"批量操作中单条失败 file={filename}，跳过", show_popups=False)

# INFO / WARNING 需要用户感知时强制弹窗
LOGGER.info(f"数据集导入完成 count={count}", show_popups=True)
LOGGER.warning(f"配置文件为空 path={path}，使用默认值", show_popups=True)
```

**选择规则**：

| 场景 | show_popups |
|---|---|
| ERROR / CRITICAL（默认） | 不传，自动弹窗 |
| except 块中的 `LOGGER.exception()` | 不传，自动弹窗 |
| ERROR 但属于批量操作中的单条，不需要用户感知 | `show_popups=False` |
| INFO 关键节点，需要用户确认知晓 | `show_popups=True` |
| WARNING 需要用户做出决策时 | `show_popups=True` |
| INFO / WARNING 仅作后台记录 | 不传，不弹窗 |

### 日志消息格式

- 使用 **中文** 编写日志消息
- 消息必须包含关键上下文，做到**可追溯**：出问题时能从日志直接定位到具体对象
- 必须携带的上下文（根据场景选择）：

| 场景 | 必须携带 |
|---|---|
| 文件/数据库操作 | `path=` / `filename=` |
| 批量操作 | `count=` （受影响数量） |
| 类别/实验操作 | `name=` / `idx=` / `experiment=` |
| 异常捕获 | 操作描述 + 关键参数（**禁止**拼接 `{e}`，``exception()`` 已自动附带 traceback） |

- 示例对比：

```python
# ❌ 不可追溯
LOGGER.exception("删除种类失败")

# ✅ 可追溯
LOGGER.exception(f"删除种类失败 idx={idx} name={self.class_names[idx]}")
```

- 避免在循环中打 `INFO` 级别日志（大量刷屏），改用 `DEBUG` 或带计数器的定期输出

### except 块日志规则

**在 `except` 块中必须使用 `LOGGER.exception()`，禁止使用 `LOGGER.error()` 或 `LOGGER.warning()`。**

``exception()`` 会自动附带 traceback，能精确定位到出错的代码行；``error()`` 只记录消息，丢失堆栈信息。

```python
# ✅ except 块中正确用法
except Exception:
    LOGGER.exception(f"保存标签失败 file={filename}")  # 自动附带 traceback，无需 as e

# ❌ 错误 —— except 块中不应使用 error()
except Exception as e:
    LOGGER.error(f"保存标签失败 file={filename}: {e}")  # 丢失堆栈，无法定位

# ❌ 错误 —— except 块中不应使用 warning()
except Exception as e:
    LOGGER.warning(f"解析数据集失败 path={dataset_path}: {e}")  # 丢失堆栈
```

**重要**：``LOGGER.exception()`` 自动附带完整 traceback，**禁止**在消息中手动拼接 `{e}` 或 `{exception}` —— 重复且会产生未使用的变量。

```python
# ❌ 错误 —— exception() 不需要手动拼接 {e}
except Exception as e:
    LOGGER.exception(f"保存标签失败 file={filename}: {e}")  # {e} 冗余，且 as e 未使用

# ✅ 正确 —— 移除 as e 和 :{e}
except Exception:
    LOGGER.exception(f"保存标签失败 file={filename}")
```

> **唯一例外**：当异常已被完整处理且 traceback 对排查无价值时（如已知原因的校验失败），
> 可用 `LOGGER.warning()` 替代（不放在 except 块中，而是用 if/else 分支）。
> 除此之外，所有 `except` 块一律使用 `LOGGER.exception()`。

### 日志格式约定

为便于日志检索和过滤，使用 `key=value` 格式嵌入上下文：

```python
# info → 关键流程节点完成
LOGGER.info(f"数据集导入完成 count={len(files)} train_val={train_val}")
LOGGER.info(f"批量更新图像 TP/FP/FN/pred_cls 完成 updated={updated}")
LOGGER.info(f"创建实验成功 name={name}")

# warning → 可恢复异常，自动处理
LOGGER.warning(f"批量操作失败 ops={ops} count={len(infos)}")
LOGGER.warning(f"数据集无效, 不存在yaml参数文件 path={dataset_path}")

# exception → 在 except 块中，自动附带 traceback
LOGGER.exception(f"保存标签失败 file={filename} task={self.task}")
```

### info 日志规范

``LOGGER.info()`` 记录**关键流程节点**，用于回答"系统在什么时候做了什么"。

**必须记录 info 的场景**：

| 场景 | 示例 |
|---|---|
| 用户触发的重要操作完成 | `LOGGER.info(f"创建项目成功 name={name} task={task}")` |
| 数据导入/导出完成 | `LOGGER.info(f"数据集导入完成 count={len(files)} train_val={train_val}")` |
| 长时间任务的开始与结束 | `LOGGER.info(f"开始训练 task={task_name} epochs={epochs}")` |
| 状态切换 | `LOGGER.info(f"切换实验成功 name={name}")` |
| 批量操作汇总 | `LOGGER.info(f"批量删除图像记录完成 deleted={deleted}")` |

**info 消息编写规则**：

```python
# ✅ 清晰 —— 描述完成的操作 + 关键参数
LOGGER.info(f"创建实验成功 name={name}")
LOGGER.info(f"删除实验成功 name={name}")
LOGGER.info(f"重命名实验成功 old={old_name} new={new_name}")
LOGGER.info(f"批量添加图像记录完成 count={len(images)}")

# ❌ 啰嗦 —— 不需要解释每个步骤
LOGGER.info(f"正在验证实验名称...")
LOGGER.info(f"名称验证通过，开始创建目录...")

# ❌ 太频繁 —— 避免在循环中打 info
for file in files:
    LOGGER.info(f"处理文件 {file}")  # 改用 DEBUG 或计数器汇总
```

**info 与 show_popups**：

- 用户直接触发的操作（创建、删除、导入、导出）→ `show_popups=True`
- 后台自动流程（定时刷新、缓存同步）→ 不传，仅记录到文件

### warning 日志规范

``LOGGER.warning()`` 记录**不影响主流程但需要关注的异常情况**，用于回答"系统遇到了什么问题但自动处理了"。

**必须记录 warning 的场景**：

| 场景 | 示例 |
|---|---|
| 文件/目录不存在但可跳过 | `LOGGER.warning(f"数据集 yaml 不存在 path={yaml_path}，使用默认值")` |
| 配置无效回退到默认值 | `LOGGER.warning(f"yaml 无效 path={path}，使用默认值")` |
| 数据内容异常但可继续 | `LOGGER.warning(f"标注为空 file={filename}，跳过")` |
| 校验不通过（业务规则） | `LOGGER.warning(f"不能删除当前打开的实验 name={name}")` |
| 操作前置条件不满足 | `LOGGER.warning(f"切换实验失败，目录不存在 name={name}")` |
| 资源清理失败 | `LOGGER.warning(f"释放 GPU 内存失败")` |
| 名称/ID 冲突 | `LOGGER.warning(f"实验名冲突，创建失败 name={name}")` |

**warning 消息编写规则**：

```python
# ✅ 清晰 —— 说明什么问题 + 关键上下文 + 处理方式
LOGGER.warning(f"数据集 yaml 不存在 path={yaml_path}，使用默认值")
LOGGER.warning(f"重命名实验失败，目标已存在 old={old_name} new={new_name}")

# ✅ 必要时配合弹窗（用户需要知道）
LOGGER.warning(f"classify 任务无可用种类，无法添加图像")
MessageDialog.warning(self.parent(), "无法添加图像",
                      "当前没有可用种类，请先在类别管理中创建种类后再添加图像。")

# ❌ 错误 —— warning 不应放在 except 块中（应改用 exception）
except Exception:
    LOGGER.warning(f"解析数据集失败: {e}")  # 丢失堆栈，无法定位问题
```

**warning vs info 的区分**：

| 维度 | `LOGGER.info()` | `LOGGER.warning()` |
|---|---|---|
| 语义 | 某件事**正常完成**了 | 某件事**没按预期走**但处理了 |
| 示例 | "创建实验成功" | "创建实验失败，名称已存在" |
| 示例 | "数据集导入完成" | "部分文件跳过，格式不支持" |

### 分层记录规则

| 层 | 是否记录 | 说明 |
|---|---|---|
| **Model** | ✅ 记录 | 纯数据/IO 层，记录 I/O 异常（exception）、关键操作完成（info）、数据异常（warning） |
| **ViewModel** | ✅ 记录 | 业务逻辑层，记录关键流程节点（info）、状态变更（info）、校验失败（warning）、异常（exception） |
| **View** | ❌ 不记录 | UI 交互由 ViewModel 信号承载，View 仅做控件读写和信号桥接，异常通过 ViewModel 信号向上传递 |
| **View（paintEvent 渲染）** | ✅ 记录 | `paintEvent` → `draw()` 调用链中的异常会被 Qt 事件循环静默吞掉，必须用 try/except + `LOGGER.exception()` 兜底 |
| **Service** | ✅ 记录 | 跨模块协调层，记录服务启动/停止（info）、跨模块调用失败（exception） |

### 记录时机

**必须记录** 的场景：

| 场景 | 级别 | 示例 |
|---|---|---|
| 外部 I/O 失败（文件读写、网络请求、数据库操作） | `exception` | `LOGGER.exception(f"写入标签文件失败 file={filename}")` |
| 数据格式/内容不符合预期 | `WARNING` | `LOGGER.warning(f"标注为空 file={filename}，跳过")` |
| 用户触发的关键操作（创建项目、开始训练、导出数据） | `INFO` | `LOGGER.info(f"开始训练 task={task_name}")` |
| 长耗时任务的开始与结束 | `INFO` | `LOGGER.info(f"数据集导入完成 count={count}")` |
| 配置回退到默认值 | `WARNING` | `LOGGER.warning(f"yaml 无效 path={path}，使用默认值")` |
| 资源清理失败（关闭文件、释放显存） | `WARNING` | `LOGGER.warning(f"释放 GPU 内存失败")` |

**不需要记录** 的场景：

| 场景 | 原因 |
|---|---|
| 正常的控制流分支（if/else 选择路径） | 不是异常，不需要追踪 |
| getter/setter 的读写 | 太频繁，无诊断价值 |
| UI 按钮点击、页面切换 | View 层不记录，由 VM 信号承载 |
| 参数校验通过的情况 | 只记录失败 |
| 纯内存操作（列表排序、字典查找） | 不会失败，无副作用 |

**判断原则**：问自己"如果这段代码静默失败，能从日志中定位到原因吗？"如果答案是"不能"，就需要加日志。

### ViewModel 错误处理模式

ViewModel 层的错误必须同时做到 **日志 + 信号 + 弹窗** 三层防护：

```python
except Exception:
    LOGGER.exception(...)          # 1. 持久化日志（可追溯，自动附带 traceback）
    self.error_occurred.emit(msg)        # 2. 发射信号（View 可监听）
    MessageDialog.critical/warning(...)  # 3. 弹窗提示（用户即时感知）
```

**弹窗选择**：

| 场景 | 弹窗方法 | 图标 |
|---|---|---|
| 用户操作失败（删除、保存、导出等） | `MessageDialog.critical(parent, title, message)` | 红色 X |
| 可恢复的警告（名冲突、路径不存在） | `MessageDialog.warning(parent, title, message)` | 黄色 ! |
| 异步任务中断（训练/验证/预测） | `MessageDialog.critical(parent, title, message)` | 红色 X |

**示例**：

```python
from openly.ui.framework.dialogs import MessageDialog

# 用户操作失败 —— critical
except Exception:
    LOGGER.exception(f"保存标签失败 file={Path(instances.im_file).name}")
    MessageDialog.critical(self.parent(), "保存标签失败",
                           f"无法保存 {Path(instances.im_file).name} 的标签")

# 业务校验失败 —— warning
if name == current_name:
    LOGGER.warning(f"不能删除当前打开的实验 name={name}")
    MessageDialog.warning(self.parent(), "删除实验失败",
                          f"无法删除 {name}，该实验正在使用中")
```

### 禁止静默空操作

**严禁** 方法在无法完成操作时静默返回（`if not condition: return`）。所有被跳过的操作必须告知用户失败原因。

**三层反馈规则**：

1. **用户触发的操作**（按钮点击、菜单选择）：必须 `MessageDialog.warning()`
   - ViewModel / Service 层额外加 `LOGGER.warning()`
   - View 层 **仅弹窗，不记录日志**（遵循分层记录规则）
2. **程序内部调用**（信号链、自动流程）：至少 `LOGGER.warning()`
3. **参数校验不通过**：弹窗中说明具体原因，ViewModel 层日志中附带上下文参数

**示例对比**：

```python
# ❌ 静默空操作 —— 用户点了按钮但什么都没发生
def toggle_paint(self) -> None:
    if self._tool is None:
        return
    ...

# ✅ ViewModel 层 —— 日志 + 弹窗
def toggle_paint(self) -> None:
    if self._tool is None:
        LOGGER.warning("toggle_paint 调用时 tool 未创建")
        MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
        return
    ...

# ✅ View 层 —— 仅弹窗，不记录日志
def _toggle_classes_panel(self) -> None:
    if self.ui.Mode_disable_rb.isChecked():
        from openly.ui.framework.dialogs import MessageDialog
        MessageDialog.warning(self, "操作失败", "禁止模式下无法展开类别面板，请先切换到编辑或新增模式")
        return
    ...
```

**常见需要反馈的场景**：

| 场景 | ViewModel / Service 层 | View 层 |
|---|---|---|
| Tool/资源未初始化 | `LOGGER.warning` + `MessageDialog.warning` ← "请先打开项目或数据集" | `MessageDialog.warning` ← "请先打开项目或数据集" |
| 数据为空 | `LOGGER.warning` + `MessageDialog.warning` ← "当前项目没有类别" | `MessageDialog.warning` ← "当前项目没有类别" |
| 功能不支持 | `LOGGER.warning` + `MessageDialog.warning` ← "当前任务类型不支持此模式" | `MessageDialog.warning` ← "当前任务类型不支持此模式" |
| 模式/状态限制 | — | `MessageDialog.warning` ← "当前模式下无法执行此操作" |


### UI 框架弹窗

项目使用 `openly.ui.framework` 中统一风格的 **无边框对话框**，**禁止** 直接使用 PySide6 自带的 ``QMessageBox`` / ``QInputDialog``：

| 禁止 | 替代 |
|---|---|
| `QMessageBox.information(...)` | `MessageDialog.information(parent, title, message)` |
| `QMessageBox.warning(...)` | `MessageDialog.warning(parent, title, message)` |
| `QMessageBox.critical(...)` | `MessageDialog.critical(parent, title, message)` |
| `QMessageBox.question(...)` | `MessageDialog.question(parent, title, message)` |
| `QInputDialog.getText(...)` | `InputDialog.get_text(parent, title, label)` |
| `QInputDialog.getInt(...)` | `InputDialog.get_int(parent, title, label, value=0)` |
| `QInputDialog.getDouble(...)` | `InputDialog.get_double(parent, title, label, value=0.0)` |
| `QInputDialog.getItem(...)` | `InputDialog.get_item(parent, title, label, items=[])` |
| `QInputDialog.getMultiLineText(...)` | `InputDialog.get_multiline_text(parent, title, label)` |

**``MessageDialog``**（[dialogs.py](openly/ui/framework/dialogs.py)）—— 替代 ``QMessageBox``：

```python
from openly.ui.framework.dialogs import MessageDialog

# 信息提示
MessageDialog.information(parent, "标题", "消息内容")

# 警告
MessageDialog.warning(parent, "标题", "消息内容")

# 错误（用户操作失败、异步任务中断）
MessageDialog.critical(parent, "标题", "消息内容")

# 询问（返回用户点击的按钮）
result = MessageDialog.question(
    parent, "确认删除", "确定要删除吗？",
    buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
)
if result == QDialogButtonBox.Yes:
    ...
```

**``InputDialog``**（[dialogs.py](openly/ui/framework/dialogs.py)）—— 替代 ``QInputDialog``：

```python
from openly.ui.framework.dialogs import InputDialog

# 文本输入 → (text, accepted)
text, ok = InputDialog.get_text(parent, "标题", "标签", default_text="")

# 密码输入
password, ok = InputDialog.get_password(parent, "标题", "标签")

# 整数输入
value, ok = InputDialog.get_int(parent, "标题", "标签", value=0, min_val=0, max_val=100)

# 浮点数输入
value, ok = InputDialog.get_double(parent, "标题", "标签", value=1.0, decimals=2)

# 下拉选择
text, ok = InputDialog.get_item(parent, "标题", "标签", items=["A", "B", "C"], current=0)

# 多行文本
text, ok = InputDialog.get_multiline_text(parent, "标题", "标签", text="")
```

> **注意**: ``MessageDialog`` 和 ``InputDialog`` 基于 ``FramelessDialog``，使用项目统一的无边框风格，与 ``MainWindow`` 视觉一致。

### try/except 保护要求

所有文件 I/O 操作必须包裹在 try/except 中：

| 操作 | 最低保护要求 |
|---|---|
| `read_yaml` / `write_yaml` / `read_json` / `write_json` / `read_csv` / `write_csv` | ✅ 必须 try/except |
| `shutil.copy` / `shutil.move` / `shutil.rmtree` / `shutil.copytree` | ✅ 必须 try/except |
| `Path.mkdir` / `Path.rename` | ✅ 必须 try/except |
| `open(path, "w")` 裸调用 | ✅ 必须改为 try/except 或用 `write_txt` 替代 |
| `cv2.fillPoly` / `cv2.findContours` | ✅ 必须 try/except |

**禁止** 使用裸 `except Exception:` 或 `except Exception: pass` 静默吞异常 —— 至少记录 `LOGGER.exception()`（附带 traceback）。

---
