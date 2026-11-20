"""参数预设（preset）加载与筛选。

预设是"不同倾向的初始化参数模板"，按大类分目录存放::

    resources/cfg/yolo/
    ├── functional/   # 功能性
    ├── hybrid/       # 综合配方
    ├── speed/        # 收敛速度
    ├── augment/      # 数据增强
    └── custom/       # 自定义（用户只命名即可保存）

用户可在 ``ParamSchemaDialog`` 顶部的「套用预设…」下拉框里一键套用。

文件格式与实验内的 ``params_<group>.json`` 保持一致（``values`` 键），
额外携带下拉框显示用的元数据::

    {
      "name": "精度优先",
      "description": "长训练 + 余弦退火 + 低学习率，追求 mAP 上限",
      "category": "hybrid",
      "branch": "train_goal",
      "order": 11,
      "tasks": "All",
      "operations": "train",
      "values": {"epochs": 300, "lr0": 0.001, "cos_lr": true}
    }

大类（``category``，与子目录名一致）：

- ``functional``（功能性）：训练目标、任务专用、运行环境、推理评估等。
  只写训练超参 / 损失权重 / 运行时开关等，不写几何与色彩增强。
- ``hybrid``（综合配方）：同时覆盖训练超参与数据增强的场景一键配方。
- ``speed``（收敛速度）：用优化器 / 学习率 / 预热等超参控制模型拟合快慢，
  不涉及 batch、缓存、AMP 等训练吞吐设置，也不改数据增强。
- ``augment``（数据增强）：增强强度、场景光照等纯增强覆盖。
- ``custom``（自定义）：用户从参数对话框保存的预设。只要求填写名称，
  文件标识、分支和排序由程序生成，并写入当前任务与当前参数分组。

分支（``branch``）决定下拉框内的二级分组标题。可叠加套用：
先选功能性训练目标，再选收敛速度与纯增强；或直接选一份综合配方。

字段说明：

- ``name`` / ``description``：下拉框文案与悬浮提示，缺省时回退文件名。
- ``category`` / ``branch``：分类元数据；缺省时 ``category`` 可从所在子目录推断。
- ``order``：同分支内排序（小的在前），缺省 999。
- ``tasks``：适用任务，``"All"`` / ``"detect,segment"`` / 列表形式均可；
  缺省或 ``All`` 表示所有任务。不匹配的预设不会出现在下拉框。
  ``branch`` 为 ``task`` 的任务专用预设例外：始终全部列出，不按当前任务过滤。
- ``operations``：适用参数分组（train/val/predict/export），规则同 ``tasks``。
- ``values``：只写需要覆盖的参数，未出现的参数保持当前值。

``values`` 中不要写 ``imgsz_w`` / ``imgsz_h``：图像尺寸与所选模型的 stride 和
预训练尺寸强相关，必须由用户按显存自行设定，代码层会忽略预设对这两个键的
改写（并记 warning）。

语义是"在此基础上覆盖"而非"整套替换"：同名键被覆盖，未写的键保持
当前值。倾向性很明确的预设（如强几何、低照度）只写决定性参数即可；
需要整档切换强度时（如默认 / 强 / 弱增强、关闭增强）再把该维度相关键写全。

预设在打开对话框时读取。对话框里「添加到预设」会把当前改动写成
新的 ``preset_*.json``，并立即刷新菜单；手工改 JSON 后重新打开对话框也会生效。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from openly.share import LOGGER, ROOT
from openly.share.file_io import read_json, write_json

PRESETS_DIR: Path = ROOT / "resources" / "cfg" / "yolo"
"""YOLO 预设根目录：``ROOT/resources/cfg/yolo/``。"""

_PRIMARY_PATTERN = "preset_*.json"
"""各类别子目录内只认 ``preset_*.json``。"""

# ═══════════════════════════════════════════════════════
# 分类常量
# ═══════════════════════════════════════════════════════

CATEGORY_FUNCTIONAL = "functional"
CATEGORY_HYBRID = "hybrid"
CATEGORY_SPEED = "speed"
CATEGORY_AUGMENT = "augment"
CATEGORY_CUSTOM = "custom"

CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_FUNCTIONAL: "功能性",
    CATEGORY_HYBRID: "综合配方",
    CATEGORY_SPEED: "收敛速度",
    CATEGORY_AUGMENT: "数据增强",
    CATEGORY_CUSTOM: "自定义",
}
"""大类英文键 → 中文显示名。"""

_CATEGORY_SUBDIRS: tuple[str, ...] = (
    CATEGORY_FUNCTIONAL,
    CATEGORY_HYBRID,
    CATEGORY_SPEED,
    CATEGORY_AUGMENT,
    CATEGORY_CUSTOM,
)
"""``yolo/`` 下按大类划分的子目录名。"""

_CATEGORY_ORDER: dict[str, int] = {
    CATEGORY_FUNCTIONAL: 0,
    CATEGORY_HYBRID: 1,
    CATEGORY_SPEED: 2,
    CATEGORY_AUGMENT: 3,
    CATEGORY_CUSTOM: 4,
}

BRANCH_LABELS: dict[str, str] = {
    # 功能性
    "train_goal": "训练目标",
    "train_mode": "训练范式",
    "task": "任务专用",
    "runtime": "运行环境",
    "eval": "推理评估",
    # 综合配方其它分支（train_goal / train_mode 也可用于综合配方）
    "distribution": "样本分布",
    "small_object": "小目标场景",
    # 收敛速度
    "convergence": "收敛档位",
    # 数据增强
    "intensity": "增强强度",
    "geometry": "几何变换",
    "color": "色彩扰动",
    "composition": "组合混合",
    "occlusion": "遮挡擦除",
    "scale": "尺度变化",
    "lighting": "场景光照",
    # 兜底
    "other": "其它",
    "custom": "自定义",
}
"""分支英文键 → 中文显示名。"""

BRANCHES_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    CATEGORY_FUNCTIONAL: (
        "train_goal", "train_mode", "task", "runtime", "eval", "other",
    ),
    CATEGORY_HYBRID: (
        "train_goal", "train_mode", "distribution", "small_object", "other",
    ),
    CATEGORY_SPEED: ("convergence", "other"),
    CATEGORY_AUGMENT: (
        "intensity", "geometry", "color", "composition",
        "occlusion", "scale", "lighting", "other",
    ),
    CATEGORY_CUSTOM: ("custom",),
}
"""各大类可选的分支键。自定义预设固定使用 ``custom``。"""

_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
"""文件标识：小写字母开头，仅字母、数字、下划线。"""

_BRANCH_ORDER: dict[str, int] = {
    # 功能性 / 综合配方共用分支键（按 category 先分组）
    "train_goal": 10,
    "train_mode": 20,
    "task": 30,
    "runtime": 40,
    "eval": 50,
    # 综合配方其它分支
    "distribution": 60,
    "small_object": 70,
    # 收敛速度
    "convergence": 80,
    # 数据增强
    "intensity": 100,
    "geometry": 110,
    "color": 120,
    "composition": 130,
    "occlusion": 140,
    "scale": 150,
    "lighting": 160,
    "other": 999,
    "custom": 1000,
}


# ═══════════════════════════════════════════════════════
# ParamPreset
# ═══════════════════════════════════════════════════════

@dataclass(frozen=True)
class ParamPreset:
    """一份参数预设。

    Attributes:
        key: 唯一标识（文件名 stem），供下拉框 ``itemData`` 使用。
        name: 显示名。
        description: 悬浮提示 / 套用确认文案。
        category: 大类键（``functional`` / ``hybrid`` / ``speed`` / ``augment``）。
        branch: 分支键（如 ``train_goal`` / ``distribution`` / ``intensity``）。
        order: 同分支内排序权重，小的在前。
        tasks: 适用任务（保持声明顺序，首项为主任务）；None 表示所有任务。
        operations: 适用参数分组；None 表示所有分组。
        values: 参数键 → 覆盖值。
        path: 预设文件路径。
    """

    key: str
    name: str
    description: str = ""
    category: str = CATEGORY_FUNCTIONAL
    branch: str = "other"
    order: int = 999
    tasks: tuple[str, ...] | None = None
    operations: tuple[str, ...] | None = None
    values: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def category_label(self) -> str:
        """大类中文名。"""
        return CATEGORY_LABELS.get(self.category, self.category)

    @property
    def branch_label(self) -> str:
        """分支中文名。"""
        return BRANCH_LABELS.get(self.branch, self.branch)

    @property
    def group_label(self) -> str:
        """下拉框分组标题，如「功能性 / 训练目标」。"""
        return f"{self.category_label} / {self.branch_label}"

    @property
    def sort_key(self) -> tuple[int, int, int, str]:
        """排序键：大类 → 分支 → order → 名称。"""
        return (
            _CATEGORY_ORDER.get(self.category, 99),
            _BRANCH_ORDER.get(self.branch, 999),
            self.order,
            self.name,
        )

    def matches(self, task: str, param_group: str) -> bool:
        """预设是否适用于指定任务与参数分组。

        Args:
            task: 当前项目任务（detect / segment / classify …）。
            param_group: 当前参数分组（train / val / predict / export）。

        Returns:
            True 表示该预设应出现在当前对话框的下拉框中。

        任务专用预设（``branch == "task"``）不按当前任务过滤，菜单里全部列出；
        仍按 ``operations`` 过滤（例如只在训练参数里出现）。
        """
        # 任务专用预设始终展示，方便在同一项目里对照各任务配方
        skip_task = self.branch == "task"
        if not skip_task and self.tasks is not None and task not in self.tasks:
            return False
        if self.operations is not None and param_group not in self.operations:
            return False
        return True


# ═══════════════════════════════════════════════════════
# 加载
# ═══════════════════════════════════════════════════════

def _parse_scope(raw: Any) -> tuple[str, ...] | None:
    """解析 ``tasks`` / ``operations`` 字段，保留声明顺序。

    支持 ``"All"``（大小写不敏感）、逗号分隔字符串、列表；
    空值或 ``All`` 返回 None，语义为"全部适用"。
    ``tasks`` 的第一项视为主任务，供新建实验选择默认预设。

    Args:
        raw: 原始字段值。

    Returns:
        去重后的适用项；None 表示不限制。
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [x.strip() for x in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw]
    elif isinstance(raw, (set, frozenset)):
        parts = [str(x).strip() for x in raw]
    else:
        return None

    ordered: list[str] = []
    for part in parts:
        if part and part not in ordered:
            ordered.append(part)
    if not ordered or any(part.lower() == "all" for part in ordered):
        return None
    return tuple(ordered)


def _parse_order(raw: Any) -> int:
    """解析 ``order`` 字段，非法值回退 999。"""
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 999


def _parse_category(raw: Any) -> str:
    """解析 ``category``，非法值回退功能性。"""
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in CATEGORY_LABELS:
            return key
    return CATEGORY_FUNCTIONAL


def _parse_branch(raw: Any) -> str:
    """解析 ``branch``，非法值回退 ``other``。"""
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key:
            return key
    return "other"


def _load_one(path: Path) -> ParamPreset | None:
    """读取单个预设文件。

    Args:
        path: JSON 文件路径。

    Returns:
        解析成功的 ``ParamPreset``；文件损坏或缺少 ``values`` 时返回 None。
    """
    try:
        data = read_json(path)
    except Exception:
        LOGGER.exception(f"读取参数预设失败 path={path}")
        return None

    if not isinstance(data, dict) or not data:
        LOGGER.warning(f"参数预设文件为空或格式非法 path={path}")
        return None

    values = data.get("values")
    if not isinstance(values, dict) or not values:
        LOGGER.warning(f"参数预设缺少 values 字段 path={path}")
        return None

    # JSON 未写 category 时，用所在子目录名推断（functional/hybrid/speed/augment）
    category_raw = data.get("category")
    if category_raw is None and path.parent.name in CATEGORY_LABELS:
        category_raw = path.parent.name

    return ParamPreset(
        key=path.stem,
        name=str(data.get("name") or path.stem),
        description=str(data.get("description") or ""),
        category=_parse_category(category_raw),
        branch=_parse_branch(data.get("branch")),
        order=_parse_order(data.get("order")),
        tasks=_parse_scope(data.get("tasks")),
        operations=_parse_scope(data.get("operations")),
        values=dict(values),
        path=path,
    )


def _iter_preset_files(directory: Path | None = None) -> list[Path]:
    """列出所有待读取的预设文件。

    扫描 ``resources/cfg/yolo/{functional,hybrid,speed,augment}/preset_*.json``。
    若传入的 ``directory`` 直接含有 ``preset_*.json``（测试用扁平目录），
    也一并收录。

    Args:
        directory: 自定义 YOLO 预设根目录（默认 ``PRESETS_DIR``），便于测试。

    Returns:
        去重后的 JSON 文件路径列表。
    """
    base = Path(directory) if directory is not None else PRESETS_DIR
    files: list[Path] = []
    try:
        if not base.is_dir():
            return []
        for sub in _CATEGORY_SUBDIRS:
            cat_dir = base / sub
            if cat_dir.is_dir():
                files.extend(sorted(cat_dir.glob(_PRIMARY_PATTERN)))
        # 兼容测试：根目录扁平放置 preset_*.json
        files.extend(sorted(base.glob(_PRIMARY_PATTERN)))
    except OSError:
        LOGGER.exception(f"扫描参数预设目录失败 dir={base}")
        return []

    seen: set[Path] = set()
    result: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(path)
    return result


def load_presets(directory: Path | None = None) -> list[ParamPreset]:
    """加载全部预设，并按大类 / 分支 / order 排序。

    Args:
        directory: 自定义主目录（默认 ``PRESETS_DIR``），便于测试。

    Returns:
        预设列表；目录不存在或无合法文件时返回空列表。
    """
    presets: list[ParamPreset] = []
    for path in _iter_preset_files(directory):
        preset = _load_one(path)
        if preset is not None:
            presets.append(preset)
    presets.sort(key=lambda p: p.sort_key)
    return presets


def task_default_preset(task: str) -> ParamPreset | None:
    """选取新建实验应套用的任务专用预设。

    只看 ``branch == "task"`` 且适用于训练的预设。优先主任务（``tasks`` 首项）
    与项目任务一致的预设，同主任务时取 ``order`` 最小的一份，因此 segment
    用「实例分割」而不是「分割高精度」，yoloe 用「YOLOE 开放词汇」而不是
    同时声明了 yoloe 的分割预设。

    Args:
        task: 项目任务或历史别名。

    Returns:
        匹配的预设；没有任务专用预设时返回 None。
    """
    from openly.share.enums.tasks import canonical_task

    name = canonical_task(task) if task else ""
    if not name:
        return None
    candidates = [
        preset for preset in load_presets()
        if preset.branch == "task"
        and preset.tasks
        and name in preset.tasks
        and (preset.operations is None or "train" in preset.operations)
    ]
    if not candidates:
        LOGGER.warning(f"未找到任务默认预设 task={name}")
        return None
    primary = [preset for preset in candidates if preset.tasks[0] == name]
    pool = primary or candidates
    pool.sort(key=lambda preset: (preset.order, preset.key))
    return pool[0]


def available_presets(task: str, param_group: str) -> list[ParamPreset]:
    """按当前任务与参数分组筛选可用预设。

    ``branch == "task"`` 的任务专用预设不受任务过滤，全部返回；
    其余预设仍要求 ``tasks`` 包含当前任务。两组都按 ``operations`` 过滤。

    Args:
        task: 当前项目任务。
        param_group: 当前参数分组。

    Returns:
        适用的预设列表（已排序）。
    """
    return [p for p in load_presets() if p.matches(task, param_group)]


# ═══════════════════════════════════════════════════════
# 保存（用户从参数对话框「添加到预设」）
# ═══════════════════════════════════════════════════════

@dataclass(frozen=True)
class PresetSpec:
    """用户填写的预设元数据，不含参数值。

    Attributes:
        key: 文件标识（不含 ``preset_`` 前缀），如 ``my_recipe``。
        name: 菜单显示名。
        description: 悬浮提示 / 套用确认文案。
        category: 大类键，决定写入哪个子目录。
        branch: 分支键。
        order: 同分支内排序，小的在前。
        tasks: 适用任务原文，``All`` 或 ``detect,segment``。
        operations: 适用参数分组原文，``All`` 或 ``train,val``。
    """

    key: str
    name: str
    description: str = ""
    category: str = CATEGORY_HYBRID
    branch: str = "other"
    order: int = 100
    tasks: str = "All"
    operations: str = "train"


def normalize_preset_key(raw: str) -> str:
    """把用户输入规范成文件标识。

    去掉首尾空白和可选的 ``preset_`` 前缀，并转为小写。
    非法字符不在这里剔除，交给 ``validate_preset_spec`` 拒绝。

    Args:
        raw: 用户在「文件标识」框里输入的文本。

    Returns:
        规范化后的标识；空输入返回空串。
    """
    text = raw.strip().lower()
    if text.startswith("preset_"):
        text = text[len("preset_"):]
    return text.strip("_")


def validate_preset_spec(spec: PresetSpec) -> str:
    """检查预设元数据是否可以落盘。

    Args:
        spec: 用户填写的元数据。

    Returns:
        空串表示通过；否则返回可直接展示给用户的原因。
    """
    if not spec.name.strip():
        return "请填写预设名称。"
    key = normalize_preset_key(spec.key)
    if not key or not _KEY_RE.match(key):
        return "文件标识需以字母开头，只能包含小写字母、数字和下划线。"
    if spec.category not in CATEGORY_LABELS:
        return "请选择预设大类。"
    branch = spec.branch.strip().lower()
    if not branch or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", branch):
        return "分支需以字母开头，只能包含小写字母、数字和下划线。"
    if spec.order < 0:
        return "排序不能为负数。"
    return ""


def preset_output_path(
    category: str,
    key: str,
    directory: Path | None = None,
) -> Path:
    """预设 JSON 的目标路径。

    Args:
        category: 大类子目录名。
        key: 文件标识（可带 ``preset_`` 前缀）。
        directory: 自定义根目录，默认 ``PRESETS_DIR``。测试时传入临时目录。

    Returns:
        ``<directory>/<category>/preset_<key>.json``。
    """
    base = Path(directory) if directory is not None else PRESETS_DIR
    slug = normalize_preset_key(key)
    return base / category / f"preset_{slug}.json"


_CUSTOM_INDEX_RE = re.compile(r"custom_(\d+)")


def make_custom_preset_spec(
    name: str,
    task: str,
    param_group: str,
    directory: Path | None = None,
) -> PresetSpec:
    """按用户输入的名称生成「自定义」预设元数据。

    大类固定为 ``custom``，分支为 ``custom``。文件标识按目录内已有
    ``custom_001`` 序号递增。同名预设复用原文件，便于覆盖更新。
    适用任务和适用操作取当前对话框，使新预设立刻出现在当前菜单中。

    Args:
        name: 用户填写的显示名。
        task: 当前项目任务。
        param_group: 当前参数分组。
        directory: 自定义根目录，默认 ``PRESETS_DIR``。

    Returns:
        可直接交给 ``write_preset`` 的元数据。
    """
    title = name.strip()
    base = Path(directory) if directory is not None else PRESETS_DIR
    cat_dir = base / CATEGORY_CUSTOM
    reused: ParamPreset | None = None
    max_index = 0
    if cat_dir.is_dir():
        for path in sorted(cat_dir.glob(_PRIMARY_PATTERN)):
            preset = _load_one(path)
            if preset is None:
                continue
            if preset.name == title and reused is None:
                reused = preset
            matched = _CUSTOM_INDEX_RE.fullmatch(normalize_preset_key(preset.key))
            if matched:
                max_index = max(max_index, int(matched.group(1)))

    if reused is not None:
        key = normalize_preset_key(reused.key)
        order = reused.order
    else:
        key = f"custom_{max_index + 1:03d}"
        order = max_index + 1

    return PresetSpec(
        key=key,
        name=title,
        category=CATEGORY_CUSTOM,
        branch="custom",
        order=order,
        tasks=(task or "").strip() or "All",
        operations=(param_group or "").strip() or "train",
    )


def _json_ready(value: Any) -> Any:
    """把参数值收成 ``write_json`` 能写的结构。"""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_ready(item) for k, item in value.items()}
    return value


def _scope_text(raw: str) -> str:
    """空白的 tasks / operations 写成 ``All``。"""
    text = raw.strip()
    return text or "All"


def write_preset(
    spec: PresetSpec,
    values: dict[str, Any],
    directory: Path | None = None,
) -> Path:
    """把一份预设写入 JSON。

    已存在的同名文件会被覆盖，调用方应先向用户确认。
    ``values`` 只应包含需要覆盖的键。

    Args:
        spec: 预设元数据。
        values: 参数键 → 覆盖值。
        directory: 自定义根目录，默认 ``PRESETS_DIR``。

    Returns:
        写入的文件路径。

    Raises:
        ValueError: 元数据不合法，或 ``values`` 为空。
    """
    error = validate_preset_spec(spec)
    if error:
        raise ValueError(error)
    if not values:
        raise ValueError("没有可写入预设的参数。")

    path = preset_output_path(spec.category, spec.key, directory)
    payload = {
        "name": spec.name.strip(),
        "description": spec.description.strip(),
        "category": spec.category,
        "branch": spec.branch.strip().lower(),
        "order": int(spec.order),
        "tasks": _scope_text(spec.tasks),
        "operations": _scope_text(spec.operations),
        "values": _json_ready(values),
    }
    write_json(path, payload)
    LOGGER.info(
        f"保存参数预设成功 name={spec.name.strip()} path={path} keys={len(values)}",
        show_popups=True,
    )
    return path


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"预设目录: {PRESETS_DIR}")
    all_presets = load_presets()
    print(f"预设数量: {len(all_presets)}")
    last_group = None
    for p in all_presets:
        if p.group_label != last_group:
            print(f"\n[{p.group_label}]")
            last_group = p.group_label
        print(
            f"  [{p.order:>3}] {p.key:<24} {p.name}"
            f" tasks={p.tasks or 'All'} ops={p.operations or 'All'}"
            f" keys={len(p.values)}"
        )

    detect_train = available_presets("detect", "train")
    print(f"\ntrain/detect 可用: {[p.name for p in detect_train]}")
    detect_names = {p.name for p in detect_train}
    # 任务专用预设不按当前任务过滤
    for task_name in ("目标检测", "分类任务", "实例分割", "姿态估计", "YOLOE 开放词汇"):
        assert task_name in detect_names, task_name
    # 非任务专用预设仍按 tasks 过滤：分类项目看不到仅检测/分割的增强
    classify_names = {p.name for p in available_presets("classify", "train")}
    assert "实例粘贴" not in classify_names
    assert "分类任务" in classify_names
    # 验证对话框不出现仅 train 的任务预设
    detect_val = {p.name for p in available_presets("detect", "val")}
    assert "目标检测" not in detect_val
    assert _parse_scope("All") is None
    assert _parse_scope("") is None
    assert _parse_scope("train,val") == ("train", "val")
    assert _parse_scope(["All"]) is None
    assert task_default_preset("detect").key == "preset_detect"
    assert task_default_preset("segment").key == "preset_segment"
    assert task_default_preset("yoloe").key == "preset_yoloe"
    assert task_default_preset("keypoints").key == "preset_pose"
    assert _parse_category("augment") == CATEGORY_AUGMENT
    assert _parse_category("hybrid") == CATEGORY_HYBRID
    assert _parse_category("speed") == CATEGORY_SPEED
    assert _parse_category("nope") == CATEGORY_FUNCTIONAL
    assert any(p.category == CATEGORY_FUNCTIONAL for p in all_presets)
    assert any(p.category == CATEGORY_HYBRID for p in all_presets)
    assert any(p.category == CATEGORY_SPEED for p in all_presets)
    assert any(p.category == CATEGORY_AUGMENT for p in all_presets)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        spec = PresetSpec(
            key="Preset_My_Recipe",
            name="我的配方",
            description="自检",
            category=CATEGORY_HYBRID,
            branch="other",
            order=50,
            tasks="detect",
            operations="train",
        )
        assert validate_preset_spec(spec) == ""
        assert validate_preset_spec(PresetSpec(key="1bad", name="x")) != ""
        saved = write_preset(
            spec, {"epochs": 10, "cos_lr": True}, directory=Path(tmp),
        )
        loaded = load_presets(Path(tmp))
        assert saved.name == "preset_my_recipe.json"
        assert len(loaded) == 1
        assert loaded[0].key == "preset_my_recipe"
        assert loaded[0].name == "我的配方"
        assert loaded[0].values["epochs"] == 10
        assert loaded[0].values["cos_lr"] is True
        assert loaded[0].tasks == ("detect",)
        assert loaded[0].order == 50
        first = make_custom_preset_spec("夜间", "detect", "train", Path(tmp))
        assert first.category == CATEGORY_CUSTOM
        assert first.key == "custom_001"
        write_preset(first, {"epochs": 3}, directory=Path(tmp))
        again = make_custom_preset_spec("夜间", "detect", "train", Path(tmp))
        assert again.key == "custom_001"
        second = make_custom_preset_spec("白天", "segment", "val", Path(tmp))
        assert second.key == "custom_002"
        assert second.tasks == "segment"
        assert second.operations == "val"
    print("✓ param_preset 自检通过")
