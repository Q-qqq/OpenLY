"""外部数据集任务类型校验。

外部数据集的标注几何决定了它实际属于哪种任务（检测 / 分割 / 旋转框 /
关键点 / 分类）。若数据集任务与当前项目任务不一致，导入后训练会因标签
列数不匹配而失败，因此在解析阶段就阻断并给出明确提示。
"""

from __future__ import annotations

from openly.modules.datasets.models.importers.types import ParsedDataset
from openly.share.enums.tasks import canonical_task

# 任务 → 界面显示名
TASK_DISPLAY_NAMES: dict[str, str] = {
    "detect": "目标检测",
    "segment": "实例分割",
    "yoloe": "YOLOE 开放词汇分割",
    "semantic": "语义分割",
    "obb": "旋转框检测",
    "pose": "关键点检测",
    "classify": "图像分类",
}

# 单行标注去掉类别索引后的坐标个数 → 可对应的任务
# detect: cx cy w h → 4
# obb: cx cy w h angle → 5
# pose: cx cy w h + K * (x y v) → 7, 10, 13 ...（4 + 3K）
# segment / yoloe / semantic: x1 y1 x2 y2 ... → 偶数且 >= 6
# 注：pose 与 segment 在 K 为偶数时坐标个数相同（如 10），需靠声明信息消歧。
_GEOMETRY_TASKS: tuple[str, ...] = ("detect", "obb", "segment", "pose")

# 标签格式互通的同组任务：组内互相导入不会产生格式冲突
_TASK_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"detect"}),
    frozenset({"obb"}),
    frozenset({"pose"}),
    frozenset({"segment", "yoloe", "semantic"}),
    frozenset({"classify"}),
)


def task_group(task: str) -> frozenset[str]:
    """返回任务所属的标签格式互通组。

    Args:
        task: 任务类型字符串（支持历史别名）。

    Returns:
        该任务所在的组；未知任务返回自身单元素集合。
    """
    name = canonical_task(task)
    for group in _TASK_GROUPS:
        if name in group:
            return group
    return frozenset({name})


class DatasetTaskMismatchError(ValueError):
    """外部数据集任务与当前项目任务不一致。

    继承 ``ValueError`` 以兼容既有 ``except ValueError`` 调用方，
    同时让上层能把「业务校验失败」与「解析异常」区分开来处理。
    """


def task_display_name(task: str) -> str:
    """任务标识 → 界面显示名。

    Args:
        task: 任务类型字符串（支持历史别名）。

    Returns:
        中文显示名；未知任务原样返回。
    """
    if not task:
        return "未知任务"
    name = canonical_task(task)
    return TASK_DISPLAY_NAMES.get(name, task)


def is_classify_task(task: str) -> bool:
    """是否为图像分类任务。"""
    return canonical_task(task) == "classify"


def coords_match_task(task: str, coord_count: int) -> bool:
    """判断单行标注的坐标个数是否符合某个任务的标签格式。

    Args:
        task: 任务类型字符串（支持历史别名）。
        coord_count: 该行标注去掉类别索引与置信度后的坐标个数。

    Returns:
        格式匹配返回 True。
    """
    if coord_count <= 0:
        # 空标注行（无目标）在任意任务下都合法
        return True
    name = canonical_task(task)
    if name == "detect":
        return coord_count == 4
    if name == "obb":
        return coord_count == 5
    if name == "pose":
        return coord_count >= 7 and (coord_count - 4) % 3 == 0
    if name in ("segment", "yoloe", "semantic"):
        return coord_count >= 6 and coord_count % 2 == 0
    return True


def tasks_for_coords(coord_count: int) -> list[str]:
    """单行标注的坐标个数可能对应的任务列表。"""
    if coord_count <= 0:
        return []
    return [t for t in _GEOMETRY_TASKS if coords_match_task(t, coord_count)]


def _normalize_declared(declared_task: str) -> str:
    """规范外部声明的任务（如 YOLO yaml 的 kpt_shape / task 字段）。"""
    name = canonical_task(declared_task) if declared_task else ""
    return name if name in TASK_DISPLAY_NAMES else ""


def infer_dataset_task(
    parsed: ParsedDataset,
    declared_task: str = "",
) -> str:
    """推断数据集实际任务。

    优先使用解析器从数据集元信息中读到的声明（如 YOLO 的 ``kpt_shape``），
    缺失时按标注几何投票：取能解释最多标注行的任务；票数相同（典型为
    pose 与 segment 的坐标个数歧义）时返回空串，交由调用方宽松处理。

    Args:
        parsed: 解析结果。
        declared_task: 数据集自身声明的任务；无声明时为空串。

    Returns:
        任务标识；无法判断时返回空串。
    """
    declared = _normalize_declared(declared_task)

    lengths: dict[int, int] = {}
    for item in parsed.items:
        for lab in item.labels:
            lengths[len(lab.coords)] = lengths.get(len(lab.coords), 0) + 1
    lengths.pop(0, None)  # 空坐标（分类任务的整图标签）不参与几何投票

    if not lengths:
        # 无任何几何标注：分类目录结构 → classify，否则无法判断
        if any(item.class_idx >= 0 for item in parsed.items):
            return "classify"
        return declared

    # 声明与几何不矛盾时直接采信声明
    if declared and all(coords_match_task(declared, n) for n in lengths):
        return declared

    scores: dict[str, int] = {}
    for coord_count, count in lengths.items():
        for task in tasks_for_coords(coord_count):
            scores[task] = scores.get(task, 0) + count
    if not scores:
        return ""
    best = max(scores.values())
    winners = [t for t, s in scores.items() if s == best]
    return winners[0] if len(winners) == 1 else ""


def check_parsed_dataset_task(
    project_task: str,
    parsed: ParsedDataset,
    declared_task: str = "",
) -> str | None:
    """校验数据集实际任务是否与当前项目任务一致。

    会回写 ``parsed.task``（推断出的数据集任务）。

    Args:
        project_task: 当前项目任务类型。
        parsed: 解析结果。
        declared_task: 数据集自身声明的任务；无声明时为空串（此时沿用
            ``parsed.task`` 中解析阶段已推断出的任务）。

    Returns:
        错误信息；一致时返回 None。
    """
    # 解析阶段已推断过的任务视为声明，避免重复推断时丢失消歧信息
    parsed.task = infer_dataset_task(parsed, declared_task or parsed.task)
    if not project_task:
        # 项目任务未知时无法校验（如项目尚未加载完成）
        return None
    project_name = task_display_name(project_task)

    # ── 分类 ↔ 非分类：结构层面就不兼容 ──
    has_geometry = any(lab.coords for item in parsed.items for lab in item.labels)
    has_image_level = any(item.class_idx >= 0 for item in parsed.items)
    if is_classify_task(project_task) and has_geometry:
        return (
            f"数据集任务不匹配：该数据集包含标注框/多边形，属于"
            f"「{task_display_name(parsed.task) or '目标检测/分割'}」任务，"
            f"当前项目任务为「{project_name}」，无法导入。"
        )
    if not is_classify_task(project_task) and has_image_level:
        return (
            "数据集任务不匹配：该数据集按类别子目录组织（图像级分类），"
            f"当前项目任务为「{project_name}」，无法导入。"
        )

    # ── 标注几何与项目任务比对 ──
    lengths = sorted({
        len(lab.coords) for item in parsed.items for lab in item.labels
    } - {0})
    if not lengths:
        # 无标注的数据集不构成任务冲突（仅导入图像）
        return None

    # 已能判定数据集任务时，按「标签格式互通组」比对，
    # 这样 pose 与 segment 在坐标个数上同形也不会误放行。
    if parsed.task and parsed.task not in task_group(project_task):
        return (
            f"数据集任务不匹配：该数据集为「{task_display_name(parsed.task)}」任务，"
            f"当前项目任务为「{project_name}」，无法导入。"
            f"请选择与项目任务一致的数据集，或新建对应任务的项目。"
        )

    matched = [n for n in lengths if coords_match_task(project_task, n)]
    if len(matched) == len(lengths):
        return None

    dataset_name = task_display_name(parsed.task) or "其他任务"
    detail = ""
    if matched:
        detail = (
            f"（其中 {'/'.join(str(n) for n in lengths if n not in matched)} "
            f"列坐标的标注与「{project_name}」格式不符）"
        )
    return (
        f"数据集任务不匹配：该数据集为「{dataset_name}」任务{detail}，"
        f"当前项目任务为「{project_name}」，无法导入。"
        f"请选择与项目任务一致的数据集，或新建对应任务的项目。"
    )
