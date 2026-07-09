"""向后兼容 shim —— 所有设置数据类已迁移至各模块。

``AppSettings`` / ``ProjectSettings`` 已迁移至 ``openly.shell.contracts``。
``ExperimentSettings`` 已迁移至 ``openly.modules.experiments.contracts``。

通过 PEP 562 __getattr__ 提供懒加载向后兼容。
"""

from __future__ import annotations

_imports_lazy = {
    "AppSettings": ("openly.shell.contracts.app_settings", "AppSettings"),
    "ProjectSettings": ("openly.shell.contracts.project_settings", "ProjectSettings"),
    "ExperimentSettings": ("openly.modules.experiments.contracts.experiment_settings", "ExperimentSettings"),
}


def __getattr__(name: str):
    """懒加载向后兼容 re-export。

    ``from openly.core.settings import AppSettings`` 仍然可用，
    但实际定义已迁移至 ``openly.shell.contracts``。
    """
    if name in _imports_lazy:
        import importlib
        mod_name, attr_name = _imports_lazy[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
