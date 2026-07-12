"""参数配置 ViewModel —— 训练/验证/预测/导出的参数管理。

从 ``APP.Make.argsconfigM.Ui_ArgsConfig`` (~822行) 提取业务逻辑。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal
from ultralytics.utils import ROOT

from openly.foundation.file_io import write_yaml

from openly.core.observable import Observable
from openly.modules.training.config.param_schema import ParamDef
from openly.modules.training.config.yolo_param_schema import YOLOParamSchema
from openly.shell.contracts.project_settings import ProjectSettings
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings


class ArgsConfigViewModel(Observable):
    """训练/验证/预测/导出参数的 ViewModel。

    通过 ``YOLOParamSchema`` 类获取参数定义，管理参数值的读取和保存。
    UI 控件的动态创建属于 View 层职责。
    """

    config_accepted = Signal(dict)  # 确认的参数配置
    config_cancelled = Signal()

    # 经验等级 → 参数键的映射（来自 cfg_status.yaml）
    LEVEL_KEYS = {
        "初学者": "beginner",
        "熟练者": "intermediate",
        "专业者": "advanced",
    }

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings

        self._param_group: str = "train"
        self._task: str = "detect"
        self._ok: bool = False
        self._values: dict[str, Any] = {}
        self._config_schema: YOLOParamSchema = YOLOParamSchema()
        self._experiment_config: dict = {}

    # ── 配置加载 ──

    def load_experiment_config(self, cfg_path: str | Path) -> dict:
        """加载实验已保存的配置。

        Args:
            cfg_path: 实验配置文件路径（train_cfg.yaml 等）。

        Returns:
            实验配置字典。
        """
        path = Path(cfg_path)
        if path.exists():
            from openly.foundation.file_io import read_yaml
            self._experiment_config = read_yaml(str(path)) or {}
        else:
            self._experiment_config = {}
        return self._experiment_config

    def save_experiment_config(self, cfg_path: str | Path) -> None:
        """保存实验配置。"""
        path = Path(cfg_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(str(path), self._values)

    # ── 参数访问 ──

    @property
    def param_group(self) -> str:
        return self._param_group

    @param_group.setter
    def param_group(self, value: str) -> None:
        self.set_prop("param_group", value)

    @property
    def task(self) -> str:
        return self._task

    @task.setter
    def task(self, value: str) -> None:
        self.set_prop("task", value)

    def get_param_definition(self, param_key: str) -> ParamDef | None:
        """获取单个参数的定义。

        Args:
            param_key: 参数键名。

        Returns:
            参数定义，若未找到返回 None。
        """
        return self._config_schema.get(param_key, self.param_group, self.task)

    def get_params_for_level(self, level: str) -> list[str]:
        """获取指定经验等级的参数键列表。

        Args:
            level: 经验等级（"初学者"/"熟练者"/"专业者"）。

        Returns:
            参数键列表。
        """
        level_key = self.LEVEL_KEYS.get(level, "beginner")
        level_params = self._config_schema.level_params.get(level_key, [])
        return list(level_params) if level_params else []

    def get_value(self, key: str, default: Any = None) -> Any:
        """获取单个参数值（优先实验配置，其次默认值）。"""
        if key in self._values:
            return self._values[key]
        if key in self._experiment_config:
            return self._experiment_config[key]
        param_def = self.get_param_definition(key)
        if param_def:
            return param_def.default if param_def.default is not None else default
        return default

    def set_value(self, key: str, value: Any) -> None:
        """设置参数值，并触发级联事件。"""
        self._values[key] = value
        self.notify_prop("values", dict(self._values))

        # 参数变化 → 级联更新
        updates = self._config_schema.on_value_changed(key, value, self.param_group, self.task)
        if not updates.is_empty():
            self.notify_prop("param_updates", updates)

    def reset_values(self) -> None:
        """重置所有参数修改，恢复为实验配置或默认值。"""
        self._values = {}
        self._experiment_config = {}
        self.notify_prop("values", {})

    @property
    def values(self) -> dict[str, Any]:
        return dict(self._values)

    def get_values(self) -> dict[str, Any]:
        """获取所有参数值。"""
        result = dict(self._experiment_config)
        result.update(self._values)
        return result

    # ── 解析 ──

    @staticmethod
    def parse_value(value_str: str, param_type: str) -> Any:
        """将字符串值解析为对应的 Python 类型。

        Args:
            value_str: 字符串值。
            param_type: 参数类型（"int", "float", "str", "bool", "list", "dict"）。

        Returns:
            解析后的 Python 值。
        """
        if param_type == "int":
            return int(float(value_str))
        elif param_type == "float":
            return float(value_str)
        elif param_type == "bool":
            if isinstance(value_str, bool):
                return value_str
            return value_str.lower() in ("true", "1", "yes")
        elif param_type == "list":
            if isinstance(value_str, list):
                return value_str
            import ast
            try:
                return ast.literal_eval(value_str)
            except (ValueError, SyntaxError):
                return [x.strip() for x in value_str.split(",")]
        elif param_type == "dict":
            if isinstance(value_str, dict):
                return value_str
            import ast
            try:
                return ast.literal_eval(value_str)
            except (ValueError, SyntaxError):
                return {}
        else:
            return value_str

    # ── 确认/取消 ──

    def accept(self) -> None:
        self.set_prop("ok", True)
        self.config_accepted.emit(self.get_values())

    def cancel(self) -> None:
        self.set_prop("ok", False)
        self.config_cancelled.emit()

    @property
    def is_accepted(self) -> bool:
        return self._ok

    # ── 模型列表 ──

    @staticmethod
    def get_available_models(task: str) -> list[str]:
        """获取指定任务的可用模型列表。"""
        import glob
        models = glob.glob(str(ROOT / "cfg" / "models" / task / "**"), recursive=False)
        return [Path(m).name for m in models]
