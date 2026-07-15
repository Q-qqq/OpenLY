"""参数配置 Schema 基类。

提供 ``ParamDef``（参数定义）、``ParamUpdates``（变化事件返回值）和
``ParamSchema``（可扩展的 schema 基类）。

子类将每个参数定义为类变量（``ParamDef`` 实例），通过 ``get(key, param_group, task)``
获取已解析动态选项的参数定义。事件通过 ``on_value_changed(key, new_value, ...)`` 统一分发。

用法::

    class MySchema(ParamSchema):
        device = ParamDef(key="device", ..., items=["CUDA:0", "CPU"])
        model = ParamDef(key="model", name="模型", ...)  # 动态选项，不填 items

        @classmethod
        def _resolve_items(cls, key, param_group, task):
            if key == "model":
                return _MODEL_DATA.get(param_group, {}).get(task, [])
            return None

        def on_value_changed(self, key, new_value, param_group, task):
            return ParamUpdates(refresh_items={"model"})

    schema = MySchema()
    schema.get("model", param_group="train", task="detect")  # → ParamDef(items=[...])
    schema.on_value_changed("task", "segment", "train", "detect")  # → ParamUpdates
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ═══════════════════════════════════════════════════════
# ParamUpdates —— 参数变化事件的返回值
# ═══════════════════════════════════════════════════════

@dataclass
class ParamUpdates:
    """参数值变化后，需要通知其他参数的更新操作集合。

    Attributes:
        refresh_items: 需要刷新选项列表的参数键集合。
        set_editable: 需要设置编辑状态的参数键 → 编辑开关映射。
        set_value: 需要自动赋值的参数键 → 值映射。
    """

    refresh_items: set[str] = field(default_factory=set)
    set_editable: dict[str, bool] = field(default_factory=dict)
    set_value: dict[str, Any] = field(default_factory=dict)

    def is_empty(self) -> bool:
        """是否为空（无任何更新操作）。"""
        return not (self.refresh_items or self.set_editable or self.set_value)


# ═══════════════════════════════════════════════════════
# ParamDef —— 单个参数定义
# ═══════════════════════════════════════════════════════

@dataclass
class ParamDef:
    """单个训练/验证/预测/导出参数的定义。

    纯数据类，描述参数在 UI 的展示方式、默认值和约束。
    使用时作为 Schema 子类的类变量赋值。

    静态选项的参数直接写 ``items=[...]``；
    动态选项的参数不填 ``items``，由 Schema 的 ``_resolve_items()`` 提供。
    """

    key: str
    """参数键名，对应 Ultralytics 训练参数名。"""

    name: str
    """中文显示名。"""

    description: str = ""
    """提示文本（tooltip）。"""

    widget_type: str = "QLineEdit"
    """Qt 控件类型: QComboBox | QCheckBox | QSpinBox | QDoubleSpinBox | QLineEdit。"""

    param_type: str = "str"
    """数据类型: int | float | bool | string | list | dict 或复合类型。"""

    default: Any = None
    """默认值。"""

    task: str = "All"
    """适用的任务范围: 'All' | 'detect,segment' | 'classify' | 'segment' | 'pose'。"""

    edit: bool = True
    """QComboBox 是否可编辑（允许用户输入自定义值）。"""

    browsable: bool = False
    """是否显示文件浏览按钮。"""

    items: list | None = None
    """ComboBox 的选项列表。动态选项留空，由 Schema._resolve_items() 提供。"""

    min: float | None = None
    """数值控件的最小值。"""

    max: float | None = None
    """数值控件的最大值。"""

    decimal: int | None = None
    """浮点控件的小数位数。"""

    step: float | None = None
    """数值控件的步长。"""

    current_value: Any = None
    """当前值，由 ``ParamSchema.on_value_changed()`` 自动维护。"""


# ═══════════════════════════════════════════════════════
# ParamSchema 基类
# ═══════════════════════════════════════════════════════

class ParamSchema:
    """参数配置 schema 基类。

    子类将每个参数定义为 ``ParamDef`` 类变量，通过 ``get(key, param_group, task)``
    获取已解析动态选项的参数定义。

    两个统一入口：

    - ``get(key, param_group, task)`` —— 返回 items 已解析的 ParamDef
    - ``value_change(key, new_value, param_group, task)`` —— 处理值变化，返回 ParamUpdates
    """

    level_params: dict[str, list[str]] = {}
    """经验等级 → 参数键列表（键使用中文: 初学者 / 熟练者 / 专业者）。"""

    section_params: dict[str, dict[str, list[str]]] = {}
    """参数分组 → 子组 → 参数键列表。"""

    def __init__(self) -> None:
        self._level: str = next(iter(self.level_params), "初学者")
        """当前经验等级，默认为 level_params 的第一个键。"""

    # ── level ──

    @property
    def level(self) -> str:
        """当前经验等级。"""
        return self._level

    @level.setter
    def level(self, value: str) -> None:
        """设置经验等级。"""
        if value in self.level_params:
            self._level = value

    # ── 统一入口 ──

    @classmethod
    def get(cls, key: str, param_group: str = "train", task: str = "detect") -> ParamDef | None:  # noqa: ARG003
        """按属性名查找 ParamDef。

        子类可重写以在返回前解析动态选项（如 ``model`` 的选项随 ``task`` 变化）。

        Args:
            key: 参数键名。
            param_group: 参数分组（train/val/predict/export）。
            task: 当前任务类型。

        Returns:
            ``ParamDef``，若未找到返回 None。
        """
        result = getattr(cls, key, None)
        return result if isinstance(result, ParamDef) else None

    def all_paramDefs(self) -> dict[str, ParamDef]:
        """获取所有参数定义（遍历类属性，筛选 ParamDef 实例）。"""
        return {k: v for k, v in vars(type(self)).items() if isinstance(v, ParamDef)}

    def get_values(self) -> dict[str, Any]:
        """获取所有参数的当前值（current_value 优先，其次 default）。"""
        result: dict[str, Any] = {}
        for key, param_def in self.all_paramDefs().items():
            val = param_def.current_value if param_def.current_value is not None else param_def.default
            if val is not None:
                result[key] = val
        return result

    def get_save_dict(self) -> dict[str, Any]:
        """获取用于持久化的参数数据（含等级和值）。

        Returns:
            {"level": 当前等级, "values": 参数键值对}
        """
        return {"level": self._level, "values": self.get_values()}

    def on_value_changed(self, key: str, new_value: Any, param_group: str, task: str) -> ParamUpdates:  # noqa: ARG002
        """参数值变化回调。

        基类默认返回空更新，并自动将 ``new_value`` 写入对应 ``ParamDef.current_value``。
        子类重写以定义级联逻辑（如 task 变化 → 刷新 model 选项），并应调用
        ``super().on_value_changed(...)`` 或自行维护 ``current_value``。

        Args:
            key: 发生变化的参数键。
            new_value: 新值。
            param_group: 当前参数分组。
            task: 当前任务类型。

        Returns:
            受影响的参数更新操作集合。
        """
        param_def = self.get(key, param_group, task)
        if param_def is not None:
            param_def.current_value = new_value
        return ParamUpdates()


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import dataclasses

    class _TestSchema(ParamSchema):
        device = ParamDef(key="device", name="驱动", param_type="string",
                          default="CUDA:0", items=["CUDA:0", "CPU"])
        model = ParamDef(key="model", name="模型", param_type="string", default="")
        epochs = ParamDef(key="epochs", name="学习周期", param_type="int", default=100)
        task = ParamDef(key="task", name="任务", param_type="string",
                        default="detect", items=["detect", "segment", "classify", "pose"])

        @classmethod
        def get(cls, key, param_group="train", task="detect"):
            param = super().get(key, param_group, task)
            if param is None:
                return None
            if key == "model":
                data = {"train": {"detect": ["yolo.yaml"]}}
                items = data.get(param_group, {}).get(task)
                if items is not None:
                    param = dataclasses.replace(param, items=items)
            return param

        def on_value_changed(self, key, new_value, param_group, task):
            result = super().on_value_changed(key, new_value, param_group, task)
            if key == "task":
                result.refresh_items.add("model")
            return result

    s = _TestSchema()

    # get 静态选项
    d = s.get("device")
    assert d.items == ["CUDA:0", "CPU"]
    print(f"device.items: {d.items}")

    # get 动态选项
    d = s.get("model", param_group="train", task="detect")
    assert d.items == ["yolo.yaml"]
    print(f"model.items (train/detect): {d.items}")

    # get 无匹配动态选项
    d = s.get("model", param_group="val", task="detect")
    assert d.items is None
    print(f"model.items (val/detect): {d.items}")

    # get 不存在的 key
    assert s.get("nonexistent") is None

    # on_value_changed 事件
    u = s.on_value_changed("task", "segment", "train", "detect")
    assert u.refresh_items == {"model"}
    assert s.get("task").current_value == "segment"
    print(f"on_value_changed(task): refresh={u.refresh_items}, current_value={s.get('task').current_value}")

    u = s.on_value_changed("epochs", 200, "train", "detect")
    assert u.is_empty()
    assert s.get("epochs").current_value == 200
    print(f"on_value_changed(epochs): empty={u.is_empty()}, current_value={s.get('epochs').current_value}")

    # all_paramDefs
    assert len(s.all_paramDefs()) == 4
    print(f"all_paramDefs: {len(s.all_paramDefs())}")

    # current_value 初始为 None
    assert s.get("device").current_value is None
    print(f"device.current_value (initial): {s.get('device').current_value}")

    print("\nParamSchema tests PASSED!")
