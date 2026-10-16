"""参数配置 ViewModel —— 将 ParamSchema 桥接到 Qt，管理参数状态和级联逻辑。

从 ``ParamSchemaDialog`` 中提取业务逻辑：
- 管理当前等级、参数组、任务类型
- 解析控件原始值 → Python 类型
- 调用 ``schema.on_value_changed`` 并通过信号通知 View 更新控件
- 按等级和 operations 过滤参数，按 section 分组提供给 View

遵循 MVVM 原则：
- ViewModel 持有纯数据/状态，不持有任何 widget 引用
- 通过 Signal 通知 View 更新 UI
- View 通过方法调用委托操作给 ViewModel
"""

from __future__ import annotations

import re
from typing import Any

from PySide6.QtCore import Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.modules.training.contracts.param_schema import (
    Level,
    ParamDef,
    ParamSchema,
    ParamUpdates,
    ParamValidationResult,
)


class ParamSchemaViewModel(Observable):
    """参数配置对话框的 ViewModel。

    职责：
    - 管理当前等级（Level）、参数组（param_group）、任务类型（task）
    - 按等级和分组提供可见参数列表
    - 解析控件原始值 → Python 类型
    - 调用 ``schema.on_value_changed`` 并发射级联更新信号
    - 错误路径记录 LOGGER

    Signals:
        level_changed: 等级变化，参数为新的等级字符串。
        params_rebuild: 需重建整个参数列表（等级或组变化时）。
        widget_refresh_items: 某个 ComboBox 需刷新选项列表。
        widget_set_editable: 某个控件需设置可编辑状态。
        widget_set_value: 程序化赋值某个控件。
    """

    # ── 信号 ──
    level_changed = Signal(str)
    """等级切换。参数: 新等级字符串（"初学"/"熟练"/"专业"）。"""

    params_rebuild = Signal()
    """需重建整个参数控件列表（等级切换或参数组变化时）。"""

    widget_refresh_items = Signal(str)
    """某个 QComboBox 需刷新选项列表。参数: 参数键名。"""

    widget_set_editable = Signal(str, bool)
    """控件的可编辑状态变化。参数: 参数键名, 是否可编辑。"""

    widget_set_value = Signal(str, object)
    """程序化设置控件值。参数: 参数键名, 新值。"""

    warning_requested = Signal(str)
    """参数校验发现需提醒用户的消息。参数: 警告消息文本。"""

    error_occurred = Signal(str)
    """错误消息。参数: 错误描述。"""

    # ── param_group → 对应的操作名（用于过滤 operations 字段）──
    # operations 中的 "All" 表示所有操作均使用该参数
    _GROUP_OPERATION_MAP: dict[str, str] = {
        "train": "train",
        "val": "val",
        "predict": "predict",
        "export": "export",
    }

    def __init__(
        self,
        schema: ParamSchema,
        param_group: str = "train",
        task: str = "detect",
        level: str = "",
        parent=None,
    ) -> None:
        """初始化 ViewModel。

        Args:
            schema: 参数配置 schema 实例。
            param_group: 当前参数分组（train/val/predict/export）。
            task: 当前任务类型。
            level: 初始经验等级，空字符串表示使用默认等级。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._schema: ParamSchema = schema
        self._param_group: str = param_group
        self._task: str = task
        self._level: str = level

        # 确保等级有效，否则使用第一个（最低）等级
        available_levels = self.available_levels
        if not level or level not in available_levels:
            self._level = available_levels[0] if available_levels else ""

        # 用项目任务校正动态选项（必须在 get() 之前，且只能用正确的 task）
        self._schema.sync_dynamic_values(self._param_group, self._task)

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def schema(self) -> ParamSchema:
        """底层参数 schema。"""
        return self._schema

    @property
    def level(self) -> str:
        """当前经验等级。"""
        return self._level

    @property
    def param_group(self) -> str:
        """当前参数分组。"""
        return self._param_group

    @property
    def task(self) -> str:
        """当前任务类型。"""
        return self._task

    @property
    def available_levels(self) -> list[str]:
        """所有可用的经验等级（按从低到高排序）。"""
        schema_levels = self._schema.level_params
        if schema_levels:
            return list(schema_levels.keys())
        return [lv.value for lv in Level]

    # ═══════════════════════════════════════════════════════
    # 参数查询
    # ═══════════════════════════════════════════════════════

    def visible_params(self) -> list[ParamDef]:
        """当前等级下可见的参数列表。

        按 category 分组排序，保持原始定义顺序。

        Returns:
            可见的 ParamDef 列表（已注入 current_value 和动态 items）。
        """
        level_keys = self._schema.level_params.get(self._level, [])
        params: list[ParamDef] = []
        for key in level_keys:
            param = self._schema.get(key, self._param_group, self._task)
            if param is not None:
                params.append(param)
        return params

    def _param_matches_operation(self, param: ParamDef) -> bool:
        """检查参数是否适用于当前 param_group 对应的操作。

        参数的操作字段（operations）为逗号分隔的操作列表，
        ``"All"`` 表示适用于所有操作。

        Args:
            param: 参数定义。

        Returns:
            True 表示该参数应在当前 param_group 下显示。
        """
        ops = param.operations
        if not ops:
            return False
        if ops == "All":
            return True
        target_op = self._GROUP_OPERATION_MAP.get(self._param_group, "")
        if not target_op:
            return False
        return target_op in [o.strip() for o in ops.split(",")]

    def get_sections(self) -> dict[str, list[ParamDef]]:
        """获取按 section 分组的参数结构。

        仅包含当前等级可见且 operations 匹配当前 param_group 的参数。

        Returns:
            {section: [ParamDef, ...]} 的字典，按 ``schema.section_order`` 排序。
        """
        all_sections = self._schema.section_params
        level_keys = set(self._schema.level_params.get(self._level, []))

        # 收集匹配操作的参数，按 section 分组
        result: dict[str, list[ParamDef]] = {}
        for section, keys in all_sections.items():
            params: list[ParamDef] = []
            for key in keys:
                if key not in level_keys:
                    continue
                param = self._schema.get(key, self._param_group, self._task)
                if param is not None and self._param_matches_operation(param):
                    params.append(param)
            if params:
                # 按 min_level 排序（初学 → 熟练 → 专业）
                result[section] = sorted(
                    params,
                    key=lambda p: list(Level).index(p.min_level),
                )

        # 按 section_order 排序
        section_order = self._schema.section_order
        if section_order:
            result = dict(sorted(
                result.items(),
                key=lambda x: section_order.index(x[0]) if x[0] in section_order else 999,
            ))

        return result

    def get_param(self, key: str) -> ParamDef | None:
        """获取指定参数的完整定义（含动态选项和当前值）。"""
        return self._schema.get(key, self._param_group, self._task)

    # ═══════════════════════════════════════════════════════
    # 值获取
    # ═══════════════════════════════════════════════════════

    def get_value(self, key: str, default: Any = None) -> Any:
        """获取单个参数的显示值。

        优先级：实例 _values > ParamDef.default > default。
        """
        param = self.get_param(key)
        raw = default
        if param is not None:
            if param.current_value is not None:
                raw = param.current_value
            elif param.default is not None:
                raw = param.default
        return raw

    def get_values(self) -> dict[str, Any]:
        """获取所有参数的当前值字典。"""
        return self._schema.get_values()

    # ═══════════════════════════════════════════════════════
    # 值变更
    # ═══════════════════════════════════════════════════════

    def set_level(self, level: str) -> None:
        """切换经验等级。

        发射 level_changed 和 params_rebuild 信号。
        """
        if level == self._level:
            return
        if level not in self.available_levels:
            LOGGER.warning(f"无效的等级 level={level}，可用: {self.available_levels}")
            return
        self._level = level
        self.level_changed.emit(level)
        self.params_rebuild.emit()

    def on_widget_value_changed(self, key: str, raw_value: Any, param_type: str) -> None:
        """控件值变更处理。

        1. 解析原始值为 Python 类型
        2. 通知 schema.on_value_changed（内部维护 _values）
        3. 通过信号发射级联更新指令给 View

        Args:
            key: 参数键名。
            raw_value: 控件原始值。
            param_type: 参数类型字符串（用于解析）。
        """
        try:
            parsed = self._parse_value(raw_value, param_type)
        except (ValueError, TypeError):
            LOGGER.exception(f"参数值解析失败 key={key} value={raw_value!r}")
            return

        updates = self._schema.on_value_changed(
            key, parsed, self._param_group, self._task
        )
        if not updates.is_empty() or updates.warning:
            self._emit_updates(updates)

    def validate(self) -> ParamValidationResult:
        """提交前校验当前参数（warning / error）。

        Returns:
            校验结果；``ok`` 为 False 时应阻止提交。
        """
        return self._schema.validate(self._param_group, self._task)

    def _emit_updates(self, updates: ParamUpdates) -> None:
        """将 ParamUpdates 转换为 Qt 信号发射。"""
        for refresh_key in updates.refresh_items:
            self.widget_refresh_items.emit(refresh_key)
        for edit_key, editable in updates.set_editable.items():
            self.widget_set_editable.emit(edit_key, editable)
        for set_key, set_val in updates.set_value.items():
            self.widget_set_value.emit(set_key, set_val)
        if updates.warning:
            self.warning_requested.emit(updates.warning)

    def reset_all(self) -> None:
        """重置所有参数为默认值并触发重建。"""
        self._schema.reset_values()
        self._schema.sync_dynamic_values(self._param_group, self._task)
        self.params_rebuild.emit()

    # ═══════════════════════════════════════════════════════
    # 值解析（从 ParamSchemaDialog 迁移）
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _parse_value(value: Any, param_type: str) -> Any:
        """将控件值解析为对应的 Python 类型。

        支持联合类型（如 ``"bool|string"``、``"int|list[int]"``），
        按 ``|`` 分隔后依次尝试解析，返回首个成功的解析结果。
        空字符串直接返回 None。
        """
        if value == "":
            return None

        types = [t.strip() for t in param_type.split("|")]
        for t in types:
            try:
                return ParamSchemaViewModel._parse_single_type(value, t)
            except (ValueError, TypeError):
                continue

        # 所有类型都解析失败，返回原值
        return value

    @staticmethod
    def _parse_single_type(value: Any, pt: str) -> Any:
        """解析单个类型，解析失败抛出 ValueError。

        支持的类型：
        - ``string`` / ``int`` / ``float`` / ``bool`` / ``optional``
        - ``list[int]``（从逗号分隔字符串解析）
        - ``dict``（仅支持直接传入 dict）
        - 未知类型回退为 ``str()``
        """
        pt = pt.strip()
        if pt == "string":
            return str(value)
        elif pt == "int":
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            return int(float(value))
        elif pt == "float":
            if isinstance(value, float):
                return value
            return float(value)
        elif pt == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lower = value.lower()
                if lower in ("true", "1", "yes"):
                    return True
                if lower in ("false", "0", "no"):
                    return False
            raise ValueError(f"无法解析为 bool: {value!r}")
        elif pt == "optional":
            if value is None or (isinstance(value, str) and value.lower() in ("none", "null")):
                return None
            raise ValueError(f"无法解析为 None: {value!r}")
        elif pt.lower() in ("list", "list[int]") or pt.lower().startswith("list["):
            if isinstance(value, list):
                return value
            if not isinstance(value, str):
                raise ValueError(f"不是字符串，无法按列表解析: {value!r}")
            s = value.strip()
            # 不含逗号或方括号的不视为列表，让联合类型继续尝试
            if "," not in s and "[" not in s:
                raise ValueError(f"不是列表格式: {value!r}")
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            parts = [x.strip() for x in s.split(",") if x.strip()]
            m = re.match(r"list\[(.+)\]", pt, re.IGNORECASE)
            inner_type = m.group(1).strip() if m else "string"
            result = []
            for p in parts:
                try:
                    result.append(ParamSchemaViewModel._parse_single_type(p, inner_type))
                except (ValueError, TypeError):
                    result.append(p)
            return result
        elif pt == "dict":
            if isinstance(value, dict):
                return value
            raise ValueError(f"不支持从字符串解析 dict: {value!r}")
        else:
            # 未知类型，视为字符串
            return str(value)
