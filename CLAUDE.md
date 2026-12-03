# OpenLY-pro

基于 PySide6 + Ultralytics 的 YOLO 标注与训练工具，MVVM 模块化。入口是 `python OpenLY.py` 或 `python -m openly`。

改代码前先读和这次改动对应的文档，不要凭记忆套用还没读过的细则。

## 始终遵守

- 新文件第一行写 `from __future__ import annotations`。联合类型用 `str | None`，不用 `Optional`、`Union`、`List`、`Dict`。
- 注释、docstring、日志、弹窗文案用中文。
- View 只做控件读写和信号桥接。ViewModel 不持有 widget。View 不直接改 ViewModel 的数据。
- 跨模块只走 Signal。连线只写在 `MainWindowView._wire_all()`。禁止 `vm._model.xxx.connect`。
- 日志只用 `from openly.share import LOGGER`。`except` 里用 `LOGGER.exception()`，消息里不要拼异常对象。
- 弹窗只用 `MessageDialog` / `InputDialog`，不用 `QMessageBox` / `QInputDialog`。
- 用户点了按钮却做不成时，要说明原因，不能静默 `return`。
- 不要手改 `*_ui.py`。改了 `.ui` 就用 `pyside6-uic` 重新生成。
- `pip install` 必须加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
- 目录、模块职责、启动顺序、跨模块信号、落盘路径、任务类型分支发生变化时，同一轮改动里同步更新文档。总览改 [docs/architecture.md](docs/architecture.md)，涉及的子模块改 `docs/modules/` 下对应文件。新增或删除模块时，补上或去掉 [架构](docs/architecture.md) 和本文件「按需阅读」表里的链接。只改函数内部实现、文档描述仍然正确时，不必改文档。

## 按需阅读

| 什么时候读 | 文档 |
|---|---|
| 不熟悉目录、启动流程、数据落在哪 | [项目架构](docs/architecture.md) |
| 改标注、画布工具、铅笔 / 选区 / 色阶 | [标注模块](docs/modules/annotation.md) |
| 改图像库、标签、导入导出、筛选 | [数据集模块](docs/modules/datasets.md) |
| 改实验列表、切换、实验设置 | [实验模块](docs/modules/experiments.md) |
| 改训练、验证、预测、导出、参数或曲线 | [训练模块](docs/modules/training.md) |
| 改启动、主窗口、菜单、项目打开顺序 | [Shell](docs/modules/shell.md) |
| 改无边框窗口、通用控件、画布、QSS | [UI 框架](docs/modules/ui.md) |
| 改路径、日志入口、任务枚举、标注数据结构 | [共享层](docs/modules/share.md) |
| 改 ViewModel 基类 | [Core](docs/modules/core.md) |
| 新建或修改 View、`.ui`、控件引用 | [Views 层 UI](docs/views.md) |
| 跨模块信号、谁负责持久化、Signal 参数类型 | [跨模块交互](docs/cross-module.md) |
| 类、文件、方法、控件怎么命名 | [命名规范](docs/naming.md) |
| docstring、类型注解、import 顺序、注释 | [注释规范](docs/comments.md) |
| 日志级别、错误处理、弹窗、文件 IO 的 try/except | [日志与反馈](docs/logging.md) |
| 安装 Python 包 | [依赖管理](docs/dependencies.md) |
