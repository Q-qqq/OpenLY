"""参数配置 Schema 基类。

提供 ``ParamDef``（参数定义）、``ParamUpdates``（变化事件返回值）、
``ParamValidationResult``（提交前校验结果）和 ``ParamSchema``（可扩展的 schema 基类）。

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

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ═══════════════════════════════════════════════════════
# Level —— 经验等级枚举
# ═══════════════════════════════════════════════════════

class Level(Enum):
    """用户经验等级，决定参数可见性。

    等级为累积关系：BEGINNER 可见的参数，INTERMEDIATE 和 ADVANCED 也可见。
    """

    BEGINNER = "初学"
    INTERMEDIATE = "熟练"
    ADVANCED = "专业"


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
        warning: 需要弹窗警告的消息（None 表示无警告）。
    """

    refresh_items: set[str] = field(default_factory=set)
    set_editable: dict[str, bool] = field(default_factory=dict)
    set_value: dict[str, Any] = field(default_factory=dict)
    warning: str | None = None

    def is_empty(self) -> bool:
        """是否为空（无任何更新操作）。warning 不影响此判断。"""
        return not (self.refresh_items or self.set_editable or self.set_value)


# ═══════════════════════════════════════════════════════
# ParamValidationResult —— 提交前参数校验结果
# ═══════════════════════════════════════════════════════

@dataclass
class ParamValidationResult:
    """参数提交前的校验结果，可同时携带多条警告与错误。

    Attributes:
        warnings: 可继续提交的提醒（如尺寸与训练值不一致）。
        errors: 阻止提交的错误（须先修正）。
        error_params: 错误消息 → 参数键。View 据此展开分组并定位到出错的控件。
    """

    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    error_params: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """是否允许提交（无错误）。"""
        return not self.errors

    def add_warning(self, message: str) -> None:
        """追加一条警告。"""
        self.warnings.append(message)

    def add_error(self, message: str, param_key: str = "") -> None:
        """追加一条错误。

        Args:
            message: 错误描述。
            param_key: 出错的参数键（可选）。提供后 View 可滚动并聚焦到该控件。
        """
        self.errors.append(message)
        if param_key:
            self.error_params[param_key] = message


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

    ``min_level`` / ``operations`` / ``section`` 内聚到 ParamDef 中，
    不再需要外部 level_params / section_params 字典手动同步。
    """

    key: str
    """参数键名，对应 Ultralytics 训练参数名。"""

    name: str
    """中文显示名；英文界面改用 ``key``（见 ``param_display_name``）。"""

    description: str = ""
    """提示文本（tooltip）。"""

    widget_type: str = "QLineEdit"
    """Qt 控件类型: QComboBox | ToggleSwitch | SliderInput | QSpinBox | QDoubleSpinBox | QLineEdit。"""

    param_type: str = "str"
    """数据类型: int | float | bool | string | list | dict 或复合类型。"""

    default: Any = None
    """默认值。"""

    # ── 元数据内聚 ──
    min_level: Level = Level.BEGINNER
    """此参数首次可见的最低经验等级（累积关系：BEGINNER → INTERMEDIATE → ADVANCED）。"""

    operations: str = ""
    """适用的操作范围，逗号分隔（如 ``"train"`` / ``"val,predict"`` / ``"All"``）。

    ``"All"`` 表示训练、验证、预测、导出四个操作均使用此参数。
    在对话框中按当前 param_group 过滤：仅当 param_group 出现在此字段中时才显示。
    """

    section: str = ""
    """参数的功能分组（如 ``"基础参数"`` / ``"超参数"`` / ``"导出配置"``）。

    在对话框中按此字段分组显示，同一分组的参数放入同一个 CollapsibleBox。
    """

    task: str = "All"
    """适用的任务范围: 'All' | 'detect,segment' | 'classify' | 'segment' | 'pose'。"""

    edit: bool = True
    """QComboBox 是否可编辑（允许用户输入自定义值）。"""

    browsable: bool = False
    """是否显示文件浏览按钮（是否需要本地获取文件）。"""

    file_filter: str = ""
    """文件选择对话框的过滤器字符串，如 ``"模型文件 (*.pt *.pth)"``。

    仅在 ``browsable=True`` 且 ``browse_directory=False`` 时生效。
    为空时使用默认值 ``"所有文件 (*)"``。
    """

    browse_directory: bool = False
    """浏览按钮是否选择目录。

    仅在 ``browsable=True`` 时生效。为 True 时弹出目录选择框，
    为 False 时按 ``file_filter`` 选择文件。
    """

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

    unit: str = ""
    """数值控件的单位后缀（如 ``"px"`` / ``"%"`` / ``"h"``），显示在输入框内。"""

    width: int | None = None
    """控件的最小宽度（像素）。"""

    height: int | None = None
    """控件的最小高度（像素）。"""

    hidden: bool = False
    """是否隐藏（True 时不出现在任何等级或分组中，自动聚合时被排除）。"""

    current_value: Any = None
    """当前值，由 ``ParamSchema.on_value_changed()`` 或 ``Schema._values`` 自动维护。

    仅在 ``ParamSchema.get()`` 返回的副本中填充，原始类变量上的此字段始终为 None。
    """


# ═══════════════════════════════════════════════════════
# ParamSchema 基类
# ═══════════════════════════════════════════════════════

class ParamSchema:
    """参数配置 schema 基类。

    子类将每个参数定义为 ``ParamDef`` 类变量，通过 ``get(key, param_group, task)``
    获取已解析动态选项的参数定义。

    参数的可变状态（当前值）存储在实例级 ``_values`` 字典中，
    不再污染类变量 ``ParamDef.current_value``，确保多实例安全。

    ``level_params`` 和 ``section_params`` 从每个 ParamDef 的
    ``min_level`` / ``operations`` / ``section`` 字段自动生成，
    无需在子类中手工维护字典。

    两个统一入口：

    - ``get(key, param_group, task)`` —— 返回 items 已解析、current_value 已注入的 ParamDef
    - ``on_value_changed(key, new_value, param_group, task)`` —— 处理值变化，返回 ParamUpdates

    子类可重写以下类变量以定义分组显示顺序：
    - ``section_order``：section 的显示顺序列表
    """

    # ── 分组显示顺序（子类重写）──
    section_order: list[str] = []
    """Section 的显示顺序，按列表先后排列。"""

    def __init__(self) -> None:
        """初始化 Schema 实例，将各参数默认值加载到 _values 字典。"""
        self._values: dict[str, Any] = {}
        self.reset_values()

    # ── 等级 / 分组（从 ParamDef 元数据自动聚合） ──

    @property
    def level_params(self) -> dict[str, list[str]]:
        """经验等级 → 参数键列表（自动从 ParamDef.min_level 聚合）。"""
        return type(self).build_level_params()

    @property
    def section_params(self) -> dict[str, list[str]]:
        """功能分组 → 参数键列表（自动从 ParamDef.section 聚合）。"""
        return type(self).build_section_params()

    @classmethod
    def _iter_params(cls, include_hidden: bool = False) -> list[tuple[str, ParamDef]]:
        """遍历所有类变量中的 ParamDef 实例。"""
        result = [(k, v) for k, v in vars(cls).items() if isinstance(v, ParamDef)]
        if not include_hidden:
            result = [(k, v) for k, v in result if not v.hidden]
        return result

    @classmethod
    def build_level_params(cls) -> dict[str, list[str]]:
        """从 ParamDef.min_level 自动生成等级→参数键列表的映射。

        等级为累积关系：每个参数对其 min_level 及以上的所有等级均可见。
        使用枚举成员在定义顺序中的索引进行比较，而非字符串值。
        """
        result: dict[str, list[str]] = {lv.value: [] for lv in Level}
        ordered = list(Level)  # [BEGINNER, INTERMEDIATE, ADVANCED]
        for key, p in cls._iter_params():
            min_idx = ordered.index(p.min_level)
            for lv in ordered[min_idx:]:  # 从 min_level 向上逐级添加
                result[lv.value].append(key)
        return result

    @classmethod
    def build_section_params(cls) -> dict[str, list[str]]:
        """从 ParamDef.section 自动生成功能分组→参数键列表的映射。

        未设置 section 的参数归入 "其他" 分组。
        """
        result: dict[str, list[str]] = {}
        for key, p in cls._iter_params():
            sec = p.section or "其他"
            result.setdefault(sec, []).append(key)
        return result

    # ── 统一入口 ──

    def get(self, key: str, param_group: str = "train", task: str = "detect") -> ParamDef | None:  # noqa: ARG002
        """按属性名查找 ParamDef，注入实例级 current_value。

        返回副本以保护类变量不受修改。
        子类可重写以在返回前解析动态选项（如 ``model`` 的选项随 ``task`` 变化）。

        Args:
            key: 参数键名。
            param_group: 参数分组（train/val/predict/export）。
            task: 当前任务类型。

        Returns:
            ``ParamDef`` 副本（含 items 和 current_value），若未找到返回 None。
        """
        result = getattr(type(self), key, None)
        if not isinstance(result, ParamDef):
            return None
        # 注入实例级当前值，返回副本不污染类变量
        return dataclasses.replace(result, current_value=self._values.get(key))

    def has_param(self, key: str) -> bool:
        """参数键是否存在于 schema 中（不解析动态选项、不改写 ``_values``）。"""
        return isinstance(getattr(type(self), key, None), ParamDef)

    def sync_dynamic_values(
        self, param_group: str = "train", task: str = "detect",
    ) -> ParamUpdates:  # noqa: ARG002
        """将动态选项的当前值约束到合法 items 内。

        基类默认无操作。子类在打开参数对话框等已知项目任务的时机调用，
        禁止在 ``get()`` 中调用，以免默认 ``task="detect"`` 误改写 ``_values``。

        Returns:
            同步过程中产生的级联更新；基类返回空更新。
        """
        return ParamUpdates()

    def validate(
        self, param_group: str = "train", task: str = "detect",
    ) -> ParamValidationResult:  # noqa: ARG002
        """提交前校验当前参数。

        基类返回空结果。子类重写并追加检查项（写入 warnings / errors）。

        Args:
            param_group: 当前参数分组。
            task: 当前任务类型。

        Returns:
            校验结果；``ok`` 为 False 时应阻止提交。
        """
        return ParamValidationResult()

    def all_paramDefs(self) -> dict[str, ParamDef]:
        """获取所有参数定义的副本（含实例级 current_value）。"""
        result: dict[str, ParamDef] = {}
        for k, v in type(self)._iter_params():
            result[k] = dataclasses.replace(v, current_value=self._values.get(k))
        return result

    @staticmethod
    def _matches_operation(param_def: ParamDef, operation: str) -> bool:
        """检查参数是否属于指定操作。

        Args:
            param_def: 参数定义。
            operation: 操作名（train/val/predict/export）。

        Returns:
            True 表示该参数应包含在指定操作的结果中。
        """
        ops = param_def.operations
        if not ops:
            return False
        if ops == "All":
            return True
        return operation in [o.strip() for o in ops.split(",")]

    def get_values(self, operation: str = "") -> dict[str, Any]:
        """获取参数的当前值（实例 _values 优先，其次 ParamDef.default）。

        Args:
            operation: 可选，按操作过滤（train/val/predict/export）。
                       为空时返回所有参数。
        """
        result: dict[str, Any] = {}
        for key, param_def in type(self)._iter_params():
            if operation and not self._matches_operation(param_def, operation):
                continue
            val = self._values.get(key)
            if val is None:
                val = param_def.default
            if val is not None:
                result[key] = val
        return result

    def on_value_changed(self, key: str, new_value: Any, param_group: str, task: str) -> ParamUpdates:  # noqa: ARG002
        """参数值变化回调。

        基类默认返回空更新，并将 ``new_value`` 写入实例级 ``_values`` 字典。
        子类重写以定义级联逻辑（如 task 变化 → 刷新 model 选项），并应调用
        ``super().on_value_changed(...)`` 或自行维护 ``_values``。

        Args:
            key: 发生变化的参数键。
            new_value: 新值。
            param_group: 当前参数分组。
            task: 当前任务类型。

        Returns:
            受影响的参数更新操作集合。
        """
        self._values[key] = new_value
        return ParamUpdates()

    def set_value(self, key: str, value: Any) -> None:
        """程序化设置参数当前值（不触发 on_value_changed 事件）。"""
        self._values[key] = value

    def get_value_or_default(self, key: str) -> Any:
        """读取参数的当前值（实例 ``_values`` 优先，缺失时回退默认值）。

        与 ``get(key).current_value`` 的区别：不解析动态选项、不构造副本，
        开销极低，适合在「已修改」判断等高频调用路径使用。

        Args:
            key: 参数键名。

        Returns:
            当前值；参数不存在时返回 None。
        """
        if key in self._values:
            return self._values[key]
        param_def = getattr(type(self), key, None)
        return param_def.default if isinstance(param_def, ParamDef) else None

    def reset_values(self) -> None:
        """将所有参数的当前值重置为各自的 default。"""
        for key, param_def in type(self)._iter_params():
            self._values[key] = param_def.default


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("ParamSchema 自检")
    print("=" * 60)

    # ── Level 枚举 ──
    assert list(Level) == [Level.BEGINNER, Level.INTERMEDIATE, Level.ADVANCED]
    assert Level.BEGINNER.value == "初学"
    print("✓ Level enum")

    # ── ParamDef 新字段 ──
    p = ParamDef(key="test", name="测试", min_level=Level.INTERMEDIATE,
                 operations="All", section="基础参数")
    assert p.min_level == Level.INTERMEDIATE
    assert p.operations == "All"
    assert p.section == "基础参数"
    assert p.current_value is None  # 类变量上始终为 None
    print("✓ ParamDef 新字段")

    # ── 自动聚合 build_level_params ──
    class _AggSchema(ParamSchema):
        a = ParamDef(key="a", name="A", min_level=Level.BEGINNER)
        b = ParamDef(key="b", name="B", min_level=Level.INTERMEDIATE)
        c = ParamDef(key="c", name="C", min_level=Level.ADVANCED)

    lp = _AggSchema.build_level_params()
    assert lp["初学"] == ["a"]                         # 初学只含 BEGINNER
    assert lp["熟练"] == ["a", "b"]                     # 熟练含 BEGINNER + INTERMEDIATE
    assert lp["专业"] == ["a", "b", "c"]                # 专业含全部
    print("✓ build_level_params")

    # ── 自动聚合 build_section_params ──
    class _SecSchema(ParamSchema):
        p1 = ParamDef(key="p1", name="P1", section="基础参数")
        p2 = ParamDef(key="p2", name="P2", section="基础参数")
        p3 = ParamDef(key="p3", name="P3", section="超参数")
        p4 = ParamDef(key="p4", name="P4", section="")
        p5 = ParamDef(key="p5", name="P5")  # 无 section

    sp = _SecSchema.build_section_params()
    assert sp["基础参数"] == ["p1", "p2"]
    assert sp["超参数"] == ["p3"]
    assert sp["其他"] == ["p4", "p5"]
    print("✓ build_section_params")

    # ── 实例属性 level_params / section_params ──
    s = _AggSchema()
    assert s.level_params["初学"] == ["a"]
    assert s.level_params["熟练"] == ["a", "b"]
    assert isinstance(s.section_params, dict)
    print("✓ instance level_params / section_params")

    # ── 实例级 _values 隔离 ──
    class _TestSchema(ParamSchema):
        device = ParamDef(key="device", name="驱动", param_type="string",
                          default="CUDA:0", items=["CUDA:0", "CPU"], operations="All", section="基础参数")
        model = ParamDef(key="model", name="模型", param_type="string", default="", operations="All", section="基础参数")
        epochs = ParamDef(key="epochs", name="学习周期", param_type="int", default=100, operations="train", section="基础参数")
        task = ParamDef(key="task", name="任务", param_type="string",
                        default="detect", items=["detect", "segment", "classify", "pose"], operations="All", section="任务与模型")

        def get(self, key, param_group="train", task="detect"):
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
    print(f"  device.items: {d.items}")

    # get 动态选项
    d = s.get("model", param_group="train", task="detect")
    assert d.items == ["yolo.yaml"]
    print(f"  model.items (train/detect): {d.items}")

    # get 无匹配动态选项
    d = s.get("model", param_group="val", task="detect")
    assert d.items is None
    print(f"  model.items (val/detect): {d.items}")

    # get 不存在的 key
    assert s.get("nonexistent") is None

    # on_value_changed 事件
    u = s.on_value_changed("task", "segment", "train", "detect")
    assert u.refresh_items == {"model"}
    assert s._values["task"] == "segment"
    print(f"  on_value_changed(task): refresh={u.refresh_items}, _values[task]={s._values['task']}")

    u = s.on_value_changed("epochs", 200, "train", "detect")
    assert u.is_empty()
    assert s._values["epochs"] == 200
    print(f"  on_value_changed(epochs): empty={u.is_empty()}, _values[epochs]={s._values['epochs']}")

    # all_paramDefs
    all_defs = s.all_paramDefs()
    assert len(all_defs) == 4
    print(f"  all_paramDefs: {len(all_defs)}")

    # current_value 来自实例 _values（初始化时已加载默认值）
    assert s.get("device").current_value == "CUDA:0"
    # get 返回的是副本，类变量不受影响
    assert _TestSchema.device.current_value is None
    print(f"  device.current_value (class var): {_TestSchema.device.current_value}")
    print(f"  device.current_value (instance via get()): {s.get('device').current_value}")

    # get_values 使用 _values（已预填充默认值，on_value_changed 覆盖了部分值）
    vals = s.get_values()
    assert vals["task"] == "segment"
    assert vals["epochs"] == 200
    assert vals["device"] == "CUDA:0"  # default（未被覆盖）
    assert vals["model"] == ""          # default
    print(f"  get_values: {vals}")

    # 多实例隔离：s2 的 _values 预填充默认值，与 s 互不干扰
    s2 = _TestSchema()
    assert s2._values == {"device": "CUDA:0", "model": "", "epochs": 100, "task": "detect"}
    s2.on_value_changed("device", "CPU", "train", "detect")
    assert s2._values["device"] == "CPU"
    assert s._values.get("device") == "CUDA:0"  # s 不受影响
    print(f"  多实例隔离: s1.device={s._values.get('device')}, s2.device={s2._values['device']}")

    # set_value
    s.set_value("epochs", 300)
    assert s._values["epochs"] == 300
    print(f"  set_value: _values[epochs]={s._values['epochs']}")

    # reset_values
    s.reset_values()
    assert s._values["epochs"] == 100
    assert s._values["device"] == "CUDA:0"
    print(f"  reset_values: _values[epochs]={s._values['epochs']}, _values[device]={s._values['device']}")

    print("\n✓ ParamSchema 自检全部通过!")
