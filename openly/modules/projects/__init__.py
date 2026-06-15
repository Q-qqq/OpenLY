"""项目管理模块 —— 项目创建、打开、删除和实验管理。

遵循 MVVM 架构：
- ``models/``: 纯 Python 数据模型（ProjectListModel）
- ``views/``: Qt UI 控件（薄壳，委托给 ViewModel）
- ``viewmodels/``: QObject ViewModel（业务逻辑、信号/槽）
"""

from openly.modules.projects.models import ProjectInfo, ProjectListModel
from openly.modules.projects.viewmodels import StartViewModel
from openly.modules.projects.views import StartView
from openly.modules.projects.project_service import ProjectService

__all__ = ["ProjectInfo", "ProjectListModel", "StartViewModel", "StartView", "ProjectService"]
