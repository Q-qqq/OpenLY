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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.enums.tasks import canonical_task
from openly.ui.framework.dialogs import MessageDialog
from openly.modules.training.contracts.param_preset import (
    ParamPreset,
    PresetSpec,
    available_presets,
    validate_preset_spec,
    write_preset,
)
from openly.modules.training.contracts.param_schema import (
    Level,
    ParamDef,
    ParamSchema,
    ParamUpdates,
    ParamValidationResult,
)
from openly.modules.training.contracts.yolo_utils import (
    existing_export_artifacts,
    infer_weight_task,
    is_aux_weight,
)

_TASK_LABELS: dict[str, str] = {
    "detect": "目标检测",
    "segment": "实例分割",
    "yoloe": "YOLOE",
    "semantic": "语义分割",
    "classify": "图像分类",
    "obb": "旋转框",
    "pose": "姿态估计",
}

# 预设值不合法（不属于下拉选项 / 无法解析）时的哨兵
_SKIP = object()

# 预设不允许改写的参数：图像尺寸与模型强耦合（stride、预训练尺寸），
# 应由用户按当前模型和显存自行设定，预设只负责训练策略
_PROTECTED_KEYS = frozenset({"imgsz_w", "imgsz_h"})


@dataclass(frozen=True)
class PresetChange:
    """预设套用时的单条参数变更。

    Attributes:
        key: 参数键名。
        name: 中文显示名。
        old_value: 当前值。
        new_value: 预设将写入的值。
    """

    key: str
    name: str
    old_value: Any
    new_value: Any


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
        # 预设列表在构造时加载一次，避免每次展开下拉框都读盘
        self._presets: list[ParamPreset] = available_presets(task, param_group)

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

        按 category 分组排序，保持原始定义顺序；同时按 operations / task 过滤。

        Returns:
            可见的 ParamDef 列表（已注入 current_value 和动态 items）。
        """
        level_keys = self._schema.level_params.get(self._level, [])
        params: list[ParamDef] = []
        for key in level_keys:
            param = self._schema.get(key, self._param_group, self._task)
            if (
                param is not None
                and self._param_matches_operation(param)
                and self._param_matches_task(param)
            ):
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

    def _param_matches_task(self, param: ParamDef) -> bool:
        """检查参数是否适用于当前项目任务。

        ``ParamDef.task`` 为 ``"All"`` 或包含当前 ``self._task`` 时可见。
        用于隐藏分类用不到的检测系增强等参数。

        Args:
            param: 参数定义。

        Returns:
            True 表示该参数应在当前任务下显示。
        """
        scope = param.task
        if not scope or scope == "All":
            return True
        return self._task in [t.strip() for t in scope.split(",")]

    def get_sections(self) -> dict[str, list[ParamDef]]:
        """获取按 section 分组的参数结构。

        仅包含当前等级可见、且 operations / task 均匹配的参数。

        Returns:
            {section: [ParamDef, ...]} 的字典，按 ``schema.section_order`` 排序。
        """
        all_sections = self._schema.section_params
        level_keys = set(self._schema.level_params.get(self._level, []))

        # 收集匹配操作与任务的参数，按 section 分组
        result: dict[str, list[ParamDef]] = {}
        for section, keys in all_sections.items():
            params: list[ParamDef] = []
            for key in keys:
                if key not in level_keys:
                    continue
                param = self._schema.get(key, self._param_group, self._task)
                if (
                    param is not None
                    and self._param_matches_operation(param)
                    and self._param_matches_task(param)
                ):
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

    def is_modified(self, key: str) -> bool:
        """参数当前值是否偏离 schema 默认值。

        Args:
            key: 参数键名。

        Returns:
            True 表示用户已修改该参数（用于行高亮与「恢复默认」按钮）。
        """
        param = self.get_param(key)
        if param is None:
            return False
        return self._schema.get_value_or_default(key) != param.default

    def reset_param(self, key: str) -> Any:
        """将单个参数恢复为 schema 默认值。

        不触发 ``on_value_changed`` 级联：默认值本身即合法状态，
        逐控件重发信号反而会引起下拉框反复刷新。

        Args:
            key: 参数键名。

        Returns:
            恢复后的默认值（可以为 ``None``，如冻结层数）；
            参数不存在时也返回 None。
        """
        param = self.get_param(key)
        if param is None:
            LOGGER.warning(f"重置参数失败，参数不存在 key={key}")
            return None
        self._schema.set_value(key, param.default)
        LOGGER.info(f"重置参数为默认值 key={key} default={param.default!r}")
        return param.default

    def modified_keys(self) -> list[str]:
        """当前所有被修改过的参数键列表。"""
        return [k for k in self._schema.get_values() if self.is_modified(k)]

    # ═══════════════════════════════════════════════════════
    # 搜索过滤
    # ═══════════════════════════════════════════════════════

    def match_param(self, key: str, keyword: str) -> bool:
        """参数是否匹配搜索关键字（键名 / 中文名 / 描述 三者任一包含）。

        Args:
            key: 参数键名。
            keyword: 已转小写的搜索关键字；空串表示全部匹配。

        Returns:
            True 表示该参数应显示。
        """
        if not keyword:
            return True
        param = self.get_param(key)
        if param is None:
            return False
        haystack = f"{param.key} {param.name} {param.description}".lower()
        return keyword in haystack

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

    def model_browse_task_message(self, file_path: str) -> str:
        """浏览 model 时检查 .pt 任务是否与当前所选任务一致。

        yaml 不检查。任务不一致、是辅助权重、或无法识别任务时返回提示文案，
        调用方应放弃这次选择。匹配时返回空字符串。

        Args:
            file_path: 用户浏览到的文件路径。

        Returns:
            需要提示用户的文案；可以接受该文件时为空字符串。
        """
        path = Path(file_path)
        if path.suffix.lower() not in {".pt", ".pth"}:
            return ""
        current = canonical_task(str(self.get_value("task") or self._task))
        current_label = _TASK_LABELS.get(current, current)
        if is_aux_weight(path.name):
            LOGGER.warning(f"浏览的模型是辅助权重 path={path.name} task={current}")
            return f"所选文件是辅助权重，不能作为{current_label}的模型。"
        weight_task = infer_weight_task(str(path))
        if not weight_task:
            LOGGER.warning(f"无法识别浏览模型的任务 path={path.name} task={current}")
            return "无法识别该权重的任务，请选择与当前任务一致的模型。"
        if canonical_task(weight_task) == current:
            return ""
        weight_label = _TASK_LABELS.get(weight_task, weight_task)
        LOGGER.warning(
            f"浏览模型任务不匹配 path={path.name} "
            f"weight_task={weight_task} task={current}"
        )
        return f"所选模型是{weight_label}权重，当前任务是{current_label}。"

    def validate(self) -> ParamValidationResult:
        """提交前校验当前参数（warning / error）。

        Returns:
            校验结果；``ok`` 为 False 时应阻止提交。
        """
        return self._schema.validate(self._param_group, self._task)

    def existing_export_paths(self) -> list[str]:
        """导出确定前，当前实验里会被本次设置覆盖的已有产物。

        只在 ``export`` 分组下检查。命名与真正导出一致：用「导出文件名」，
        留空时沿用所选权重的文件名，再按导出格式补后缀。

        Returns:
            已存在的产物绝对路径。没有冲突、或当前不是导出时为空列表。
        """
        if self._param_group != "export":
            return []
        found = existing_export_artifacts(
            str(self.get_value("export_name") or ""),
            str(self.get_value("model") or ""),
            str(self.get_value("format") or ""),
            self.get_value("quantize"),
        )
        if found:
            LOGGER.warning(
                f"导出将覆盖已有模型 count={len(found)} "
                f"paths={[path.name for path in found]}"
            )
        return [str(path) for path in found]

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
    # 预设
    # ═══════════════════════════════════════════════════════

    @property
    def presets(self) -> list[ParamPreset]:
        """当前任务 / 参数分组下可用的预设列表。"""
        return self._presets

    def reload_presets(self) -> None:
        """重新扫描预设目录（用户新增或修改 JSON 后调用）。"""
        self._presets = available_presets(self._task, self._param_group)

    def collect_preset_values(self) -> dict[str, Any]:
        """收集可写入预设的当前参数。

        只收录相对 schema 默认值有改动、且属于当前任务和参数分组的键。
        图像宽高（``imgsz_w`` / ``imgsz_h``）与模型强相关，不写入预设。

        Returns:
            参数键 → 当前值。没有改动时返回空字典。
        """
        values: dict[str, Any] = {}
        for key, param in self._schema.all_paramDefs().items():
            if key in _PROTECTED_KEYS:
                continue
            if not self._param_matches_operation(param):
                continue
            if not self._param_matches_task(param):
                continue
            current = self._schema.get_value_or_default(key)
            if current == param.default:
                continue
            values[key] = current
        return values

    def save_user_preset(
        self, spec: PresetSpec, values: dict[str, Any],
    ) -> Path | None:
        """把当前参数改动保存为预设文件，并刷新预设列表。

        Args:
            spec: 用户填写的预设属性。
            values: ``collect_preset_values`` 的结果。

        Returns:
            写入路径；校验失败或写盘失败时返回 None（已弹窗）。
        """
        if not values:
            LOGGER.warning("保存参数预设失败，当前参数均为默认值")
            MessageDialog.warning(
                self.parent(), "无法添加预设",
                "当前参数均为默认值，没有可写入预设的改动。\n"
                "图像宽高不会写入预设。",
            )
            return None
        error = validate_preset_spec(spec)
        if error:
            LOGGER.warning(f"保存参数预设校验失败 name={spec.name} reason={error}")
            MessageDialog.warning(self.parent(), "无法添加预设", error)
            return None
        try:
            path = write_preset(spec, values)
        except Exception:
            LOGGER.exception(f"保存参数预设失败 name={spec.name} key={spec.key}")
            MessageDialog.critical(
                self.parent(), "保存预设失败",
                f"无法写入预设「{spec.name.strip() or spec.key}」",
            )
            return None

        self.reload_presets()
        saved_path = path.resolve()
        visible = any(
            preset.path is not None and preset.path.resolve() == saved_path
            for preset in self._presets
        )
        if not visible:
            self.warning_requested.emit(
                f"预设「{spec.name.strip()}」已保存到\n{path}\n\n"
                "按当前任务或操作筛选后，它不会出现在本对话框的预设菜单中。"
            )
        return path

    def preview_preset(self, preset: ParamPreset) -> tuple[list[PresetChange], list[str]]:
        """预览套用预设后的参数变更，不写入任何值。

        跳过规则与 ``apply_preset`` 一致：受保护键、未知参数、类型不匹配、
        不在下拉选项内。当前值与预设值相等的项不计入变更。

        Args:
            preset: 待预览的预设。

        Returns:
            ``(changes, skipped)``：将真正改写的参数列表，以及会被跳过的键。
        """
        changes: list[PresetChange] = []
        skipped: list[str] = []
        for key, raw in preset.values.items():
            if key in _PROTECTED_KEYS:
                skipped.append(key)
                continue
            param = self._schema.get(key, self._param_group, self._task)
            if param is None:
                skipped.append(key)
                continue
            parsed = self._coerce_preset_value(key, raw, param)
            if parsed is _SKIP:
                skipped.append(key)
                continue
            old = self._schema.get_value_or_default(key)
            if old == parsed:
                continue
            changes.append(
                PresetChange(
                    key=key,
                    name=param.name,
                    old_value=old,
                    new_value=parsed,
                )
            )
        return changes, skipped

    def apply_preset(self, preset: ParamPreset) -> list[str]:
        """把预设值套用到当前 schema。

        只覆盖预设声明的键；未声明的参数保持原值。跳过四类值：
        参数不属于当前 schema、属于不可覆盖的参数（``imgsz_w`` / ``imgsz_h``）、
        值不在下拉选项内、值无法解析为目标类型。跳过项会记录 warning 日志
        并在 View 层弹窗提示，便于发现预设写错。

        图像尺寸不在预设可改范围：它与所选模型的 stride 和预训练尺寸强相关，
        由用户按显存自行设定；预设只负责训练策略。

        注意语义是"在此基础上覆盖"：预设未写的键（如 ``slice``）会保留当前
        值。因此每份预设应把同一维度上的键写全，切换倾向时才不会受上一个
        预设的残留值影响。

        套用后按依赖链同步动态选项（task → model → model_scale → imgsz），
        并通过 ``params_rebuild`` 让 View 整体重建控件树——预设会同时改动
        几十个参数，逐控件发信号既不必要也容易漏。

        Args:
            preset: 待套用的预设。

        Returns:
            被跳过的参数键列表（空列表表示全部生效）。
        """
        changes, skipped = self.preview_preset(preset)
        for change in changes:
            self._schema.set_value(change.key, change.new_value)
        for key in skipped:
            if key in _PROTECTED_KEYS:
                LOGGER.warning(
                    f"预设试图改写受保护参数，已忽略 key={key} preset={preset.key}"
                )

        self._schema.sync_dynamic_values(self._param_group, self._task)
        if skipped:
            LOGGER.warning(f"预设部分参数未生效 preset={preset.key} skipped={skipped}")
        LOGGER.info(
            f"套用参数预设完成 preset={preset.key} applied={len(changes)}"
        )
        self.params_rebuild.emit()
        if skipped:
            self.warning_requested.emit(
                f"预设「{preset.name}」有 {len(skipped)} 项参数未生效：\n"
                + "\n".join(f"· {k}" for k in skipped)
            )
        return skipped

    def _coerce_preset_value(self, key: str, raw: Any, param: ParamDef) -> Any:
        """将预设中的原始值转换为控件可接受的值。

        Args:
            key: 参数键。
            raw: 预设中的原始值。
            param: 参数定义（用于取得 items / param_type）。

        Returns:
            转换后的值；无法使用时返回 ``_SKIP``。
        """
        try:
            parsed = self._parse_value(raw, param.param_type)
        except (ValueError, TypeError):
            LOGGER.warning(
                f"预设值类型不匹配 key={key} value={raw!r} type={param.param_type}"
            )
            return _SKIP

        # 不可编辑的 ComboBox：值必须落在选项内，否则控件会静默选中第一项
        if param.widget_type == "QComboBox" and param.items and not param.edit:
            if str(parsed) not in [str(x) for x in param.items]:
                LOGGER.warning(
                    f"预设值不在可选项中 key={key} value={parsed!r} items={param.items}"
                )
                return _SKIP
        return parsed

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
