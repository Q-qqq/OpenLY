"""OpenLY 版本号唯一来源。

升级版本时只需修改本文件的 ``__version__``：

- 运行时窗口标题、启动日志直接读取它；
- ``AppSettings`` / ``ExperimentSettings`` 持久化时记录它；
- 构建阶段 ``tools/gen_version_info.py`` 从它生成 PyInstaller
  版本资源，Inno Setup 安装包再从 ``OpenLY.exe`` 读取，无需二次手写。

格式遵循 SemVer：``MAJOR.MINOR.PATCH``；预发布可写
``3.1.0-beta.1``（写入 Windows 版本资源时只保留数字部分）。
"""

from __future__ import annotations

__version__ = "3.0.0"
