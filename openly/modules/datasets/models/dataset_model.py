"""数据集纯 Python 模型。

从 ``APP.Data.datasets.Dataset(QObject)`` 完整迁移。
无 Qt 依赖。信号接口由 ``DatasetViewModel`` 提供。

本模块是数据集管理的核心数据层，负责：
- 图像文件的增删改查与磁盘 I/O
- YOLO 格式标签的读写与验证
- 类别（class）的 CRUD 及标签文件级联修改
- 数据集划分（train/val/no_label）管理
- 混淆矩阵的持久化
- 统计信息（各类别/各划分的图像数量）

所有耗时操作（文件复制、标签解析）均通过 ``ThreadPool`` 并行执行，
进度反馈通过回调机制传递给上层 ``DatasetViewModel``。
"""

from __future__ import annotations

# ── 标准库 ──────────────────────────────────────────────
import glob as glob_module
import os
import threading
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Callable

from openly.modules.datasets.contracts.label_data import LabelData

# ── 第三方库 ────────────────────────────────────────────
import cv2
import numpy as np

# ── Ultralytics 工具 ────────────────────────────────────
from ultralytics.data.utils import IMG_FORMATS, cv2_readimg
from ultralytics.utils import LOGGER, PROGRESS_BAR, NUM_THREADS, yaml_save

# ── 本地模块 ────────────────────────────────────────────
from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.data.validation import format_im_files
from openly.foundation.paths import remove_project_from_path
from openly.data.image_db import ImageDatabase
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.task_models import (
    TASK_MODEL_MAP, BaseTaskModel, DetectTaskModel,
)


class DatasetModel:
    """数据集纯数据模型 —— 管理图像、标签、类别和数据库操作。

    职责边界：
    - 持有项目设置、实验设置与数据库引用
    - 提供所有数据操作的纯逻辑实现（无 Qt 依赖）
    - 通过回调机制向外部通知状态变化

    所有 Qt 信号已被移除，替换为可选的回调列表。
    Qt 信号接口由 ``DatasetViewModel`` 提供。

    ``self.data`` 由 ``BaseTaskModel`` 持有和管理，
    包括 data.yaml 的加载、持久化及类别 CRUD。

    线程安全：
    - ``self.lock`` 提供基础的线程互斥锁
    - 批量 I/O 操作通过 ``ThreadPool`` 并行化
    """

    # ═══════════════════════════════════════════════════════
    # 构造函数 & 回调管理
    # ═══════════════════════════════════════════════════════

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        db: ImageDatabase | None = None,
    ) -> None:
        """初始化数据集模型。

        Args:
            proj_settings: 项目设置（包含项目名称、路径等）。
            exp_settings: 实验设置（包含预测结果路径等）。
            db: 图像数据库实例，为 None 时自动创建默认实例。
        """
        # ── 外部依赖 ──
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings
        self.db = db or ImageDatabase()

        # ── 任务状态 ──
        self.task: str = ""                        # 当前任务类型字符串
        self._task_model: BaseTaskModel | None = None  # 任务策略实例

        # ── 数据集状态 ──
        self.lock = threading.Lock()  # 线程安全锁

        # ── 回调注册表（替代 Qt 信号） ──
        self._callbacks: dict[str, list[Callable]] = {
            "images_added": [],       # 参数: (img_infos: list[ImageInfo])
            "images_updated": [],     # 参数: (old_files, new_infos, reselect: bool)
            "images_deleted": [],     # 参数: (filenames: list[str])
            "tip": [],                # 参数: (message: str)
            "tags_updated": [],       # 参数: (tags: list[str])
        }

    # ── 回调管理 ──────────────────────────────────────────

    def on(self, event: str, callback: Callable) -> None:
        """注册事件回调。

        Args:
            event: 事件名称（"images_added" | "images_updated" | ...）。
            callback: 回调函数，签名需与事件约定一致。
        """
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    def _emit(self, event: str, *args: Any) -> None:
        """触发事件，调用所有注册的回调。

        Args:
            event: 事件名称。
            *args: 传递给回调的参数。
        """
        for cb in self._callbacks.get(event, []):
            cb(*args)

    # ── 向后兼容属性（委托给 task_model） ──────────────────

    @property
    def use_classify(self) -> bool:
        """是否分类任务。"""
        return self.task == "classify"

    @property
    def use_detect(self) -> bool:
        return self.task in ("detect", "v5detect")

    @property
    def use_segments(self) -> bool:
        return self.task in ("segment", "v5segment")

    @property
    def use_keypoints(self) -> bool:
        return self.task == "pose"

    @property
    def use_obb(self) -> bool:
        return self.task == "obb"

    # ═══════════════════════════════════════════════════════
    # 初始化 & 任务配置
    # ═══════════════════════════════════════════════════════

    def init_project(self, project_path: str, task: str = "") -> None:
        """初始化项目数据集。

        设置任务类型、数据集根目录和数据库路径。
        数据集根目录由 task model 管理，各任务类型自行决定默认路径。

        Args:
            project_path: 项目根路径。
            task: 项目任务类型（"detect" | "segment" | "pose" | "obb" | "classify"）。
        """
        self.task = task
        task_cls = TASK_MODEL_MAP.get(task, DetectTaskModel)
        self._task_model = task_cls()
        # 数据集根目录由 task model 管理
        self._task_model.load_data(self._task_model.default_root(project_path))
        # 数据库文件存放在项目 data/ 子目录下
        self.db.set_db_path(str(Path(project_path) / "data" / "data.db"))



    # ═══════════════════════════════════════════════════════
    # 数据集属性（路径 & 元数据）
    # ═══════════════════════════════════════════════════════

    @property
    def classes(self) -> list[str]:
        """类别名称列表。委托给 ``_task_model.names``。"""
        return self._task_model.names if self._task_model else []

    @property
    def train_dir(self) -> Path:
        """训练集图像目录。委托给 ``_task_model.get_train_path()``。"""
        return self._task_model.get_train_path() if self._task_model else Path(".")

    @property
    def val_dir(self) -> Path:
        """验证集图像目录。委托给 ``_task_model.get_val_path()``。"""
        return self._task_model.get_val_path() if self._task_model else Path(".")

    @property
    def no_label_dir(self) -> Path:
        """无标签图像存放目录。

        位于 ``<项目名>/data/no_label/``，用于存放尚未标注的图像。
        """
        p = Path(self.proj_settings.name) / "data" / "no_label"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_train_val_dir(self, train_val: str) -> Path:
        """根据划分类型返回对应的数据目录。

        Args:
            train_val: "train" | "val" | 其他（默认返回 no_label 目录）。

        Returns:
            对应的 Path 对象。
        """
        if train_val == "train":
            return self.train_dir
        elif train_val == "val":
            return self.val_dir
        return self.no_label_dir

    def save_data(self) -> None:
        """将 data 字典持久化到 YAML 文件。委托给 ``_task_model.save_data()``。"""
        if self._task_model is not None:
            self._task_model.save_data()

    # ═══════════════════════════════════════════════════════
    # 图像 I/O（读取、缩略图、文件发现）
    # ═══════════════════════════════════════════════════════

    def img_infos(self) -> list[ImageInfo]:
        """从数据库查询所有图像信息并转换为 ImageInfo 列表。"""
        return [ImageInfo.from_dict(r) for r in self.db.query_images()]

    def read_image(self, im_file: str) -> tuple[np.ndarray, tuple[int, int]]:
        """读取图像文件，返回像素数组和尺寸。

        Args:
            im_file: 图像文件路径。

        Returns:
            (img: [H, W, C] numpy 数组, (h, w): 高宽元组)。
        """
        img = cv2_readimg(im_file)
        h, w = img.shape[:2]
        return img, (h, w)

    def get_thumbnail_path(self, im_file: str) -> Path:
        """根据原图路径计算缩略图存储路径。

        缩略图存放在 ``<项目>/data/thumbnails/thumb_<原图名>.png``。
        """
        thumb_dir = Path(self.proj_settings.name) / "data" / "thumbnails"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        return thumb_dir / ("thumb_" + Path(im_file).stem + ".png")

    def save_thumbnail(self, im_file: str) -> tuple[Path, int, int]:
        """生成并保存缩略图（如不存在）。

        缩略图缩放策略：将最大边缩放到 200 像素。

        Args:
            im_file: 原图路径。

        Returns:
            (thumb_path, h, w): 缩略图路径及原图高宽。
        """
        thumb_path = self.get_thumbnail_path(im_file)
        img, (h, w) = self.read_image(im_file)
        if not thumb_path.exists():
            # 计算缩放比例，使最大边不超过 200px
            s = min(200 / h, 200 / w) if h > 0 and w > 0 else 1.0
            thumb = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(thumb_path), thumb)
        return thumb_path, h, w

    def get_img_info(self, im_file: str) -> ImageInfo:
        """获取单张图像的完整信息。

        优先从数据库查询已有记录，否则创建新的 ImageInfo
        （包括生成缩略图和读取类别信息）。

        Args:
            im_file: 图像文件路径。

        Returns:
            ImageInfo 实例，train_val 默认为 "no_label"。
        """
        filename = Path(im_file).name
        # 尝试从数据库获取已有信息
        old = self.db.query_images(f"WHERE filename='{filename}'")
        if old:
            info = ImageInfo.from_dict(old[0])
            return info
        # 数据库无记录
        raise FileNotFoundError(f"图像文件不存在: {im_file}")

    def new_img_info(self, im_file: str, train_val: str = "no_label") -> ImageInfo:
        """为新添加的图像从磁盘创建 ImageInfo。

        生成缩略图、读取宽高和类别信息，返回完整的 ImageInfo 实例。
        用于 ``addData`` 中新复制文件的元数据初始化（此时文件尚未入库）。

        Args:
            im_file: 图像文件绝对路径。
            train_val: 数据划分（"train" | "val" | "no_label"）。

        Returns:
            新创建的 ImageInfo 实例。
        """
        _, h, w = self.save_thumbnail(im_file)
        info = ImageInfo(
            filename=Path(im_file).name,
            width=w,
            height=h,
            last_modified=os.path.getmtime(im_file),
            categories=self.get_categories(im_file),
            train_val=train_val,
            added_date=time.time(),
        )
        return info

    def get_image_path(self, info: ImageInfo) -> Path:
        """从 ImageInfo 的 filename 和 train_val 推导图像全路径。

        训练图像不允许同名，通过 train_val 确定目录后拼接 filename。
        分类任务还需通过 categories 确定子目录。

        Args:
            info: ImageInfo 实例（需包含 filename、train_val、categories）。

        Returns:
            图像文件的绝对 Path。
        """
        base = self.get_train_val_dir(info.train_val)
        if self.task == "classify" and info.train_val != "no_label" and info.categories:
            base = base / info.categories
        return base / info.filename

    def get_img_files(self, img_path: str | list[str]) -> list[str]:
        """从目录或文件列表中提取所有符合格式的图像文件路径。

        支持三种输入：
        - 目录路径：递归搜索目录下所有图像
        - 文本文件：逐行读取路径（支持相对路径 ./ 转换）
        - 路径列表：逐个处理

        Args:
            img_path: 单个路径或路径列表。

        Returns:
            排序后的绝对路径列表（仅包含 IMG_FORMATS 中的格式）。

        Raises:
            FileNotFoundError: 路径不存在时抛出。
        """
        f = []
        for p in img_path if isinstance(img_path, list) else [img_path]:
            p = Path(p)
            if p.is_dir():
                # 目录 → 递归搜索所有文件
                f += glob_module.glob(str(p / "**" / "*.*"), recursive=True)
            elif p.is_file():
                # 文本文件 → 逐行读取路径
                with open(p, encoding="utf-8") as t:
                    lines = t.read().strip().splitlines()
                    parent = str(p.parent) + os.sep
                    # 将 ./ 开头的相对路径转换为绝对路径
                    f += [x.replace("./", parent) if x.startswith("./") else x for x in lines]
            else:
                raise FileNotFoundError(f"{p} does not exist")
        # 过滤：仅保留 IMG_FORMATS 中定义的有效图像格式
        return sorted(x.replace("/", os.sep) for x in f if x.split(".")[-1].lower() in IMG_FORMATS)

    # ═══════════════════════════════════════════════════════
    # 添加 / 移动 / 删除 图像数据
    # ═══════════════════════════════════════════════════════

    def _batch_check_existing(self, im_files: list[str]) -> set[str]:
        """批量查询数据库中已存在的文件名集合。

        使用 SQL IN 子句一次性查询，避免 N 次独立查询。

        Args:
            im_files: 图像文件路径列表。

        Returns:
            已存在于数据库中的文件名字集合。
        """
        filenames = [Path(f).name for f in im_files]
        # 分批查询：单次 IN 子句不宜过长
        existing: set[str] = set()
        batch_size = 500
        for i in range(0, len(filenames), batch_size):
            batch = filenames[i:i + batch_size]
            placeholders = "','".join(batch)
            rows = self.db.query_images(f"WHERE filename IN ('{placeholders}')")
            existing.update(r["filename"] for r in rows)
        return existing

    def addData(self, im_files: list[str], train_val: str = "no_label") -> None:
        """批量添加图像到数据集。

        流程：
        1. 格式化路径并过滤无效文件
        2. 批量查重（已存在于数据库中的跳过）
        3. 委托 ``_task_model.add_data()`` 并行复制图像及标签
        4. 写入数据库并触发回调

        Args:
            im_files: 待添加的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "no_label"）。
        """
        im_files = format_im_files(im_files)

        if not im_files:
            self._emit("tip", "没有可添加的文件")
            return

        train_val_dir = self.get_train_val_dir(train_val)

        # ── 过滤无效文件 ──
        PROGRESS_BAR.start(f"检查文件: {train_val}", "Start...", [0, 0], True)

        valid_files: list[str] = []
        error_count = 0
        for im_file in im_files:
            if Path(im_file).exists():
                valid_files.append(im_file)
            else:
                error_count += 1

        if error_count:
            self._emit("tip", f"跳过 {error_count} 个不存在的文件")
            LOGGER.warning(f"跳过 {error_count} 个不存在的文件")

        if not valid_files:
            PROGRESS_BAR.close()
            self._emit("tip", "没有可添加的文件（所有文件均不存在）")
            return

        # 批量查重
        existing_names = self._batch_check_existing(valid_files)
        new_files = [f for f in valid_files if Path(f).name not in existing_names]

        skipped = len(valid_files) - len(new_files)
        if skipped > 0:
            self._emit("tip", f"跳过 {skipped} 个已存在的文件")

        if not new_files:
            PROGRESS_BAR.close()
            self._emit("tip", "没有可添加的文件（全部已存在）")
            return

        # ── 并行复制并写入数据库（目标子目录由 task model 内部决定）──
        PROGRESS_BAR.start(f"加载图像：{train_val}", "Start...", [0, len(new_files)], True)
        img_infos: list[ImageInfo] = []

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.starmap(
                func=self._task_model.add_data,
                iterable=[(f, train_val_dir, train_val) for f in new_files],
            )
            for i, new_im_file in enumerate(result):
                info = self.new_img_info(new_im_file, train_val)
                img_infos.append(info)
                self.db.addImage(**info.to_dict())
                PROGRESS_BAR.setValue(i + 1, f"{new_files[i][0]} -> {info.filename}")
                if PROGRESS_BAR.isStop():
                    break

        if train_val != "no_label" and self.task != "classify":
            self.update_imgs_path_txt(train_val)

        self._emit("images_added", img_infos)
        PROGRESS_BAR.close()

    def changeData(
        self, img_infos: list[ImageInfo], train_val: str, cls_name: str = "", reselect: bool = True,
    ) -> list[str]:
        """批量移动图像到指定数据划分。

        通过 ``ThreadPool`` 并行移动文件，委托 ``_task_model.change_data()``
        处理图像及标签文件的迁移。

        Args:
            img_infos: 待移动的图像信息列表。
            train_val: 目标划分（"train" | "val" | "no_label"）。
            cls_name: 分类任务的子目录名（仅 classify 使用）。
            reselect: 是否触发重选信号。

        Returns:
            移动后图像文件路径列表。
        """
        if self.task != "classify" or train_val == "no_label":
            assert cls_name == "", "changeData: cls_name 仅分类任务可用"
        PROGRESS_BAR.start(f"To {train_val}", "Start...", [0, len(img_infos)], True)
        data_path = self.get_train_val_dir(train_val) / cls_name if cls_name else self.get_train_val_dir(train_val)
        data_path.mkdir(parents=True, exist_ok=True)

        old_im_files = []
        new_img_infos = []

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.starmap(
                func=self._task_model.change_data,
                iterable=[
                    (info, str(self.get_image_path(info)), str(data_path), train_val)
                    for info in img_infos
                ],
            )
            for i, info in enumerate(result):
                old_info = img_infos[i]
                old_filename = old_info.filename
                self.db.changeImage(old_filename=old_filename, **info.to_dict())
                old_im_files.append(str(self.get_image_path(old_info)))
                new_img_infos.append(info)
                PROGRESS_BAR.setValue(i + 1, f"{old_filename} -> {info.filename}")
                if PROGRESS_BAR.isStop():
                    break

        PROGRESS_BAR.close()
        self.update_imgs_path_txt("train")
        self.update_imgs_path_txt("val")
        self._emit("images_updated", old_im_files, new_img_infos, reselect)
        return [str(self.get_image_path(i)) for i in new_img_infos]

    def deleteData(self, filenames: list[str]) -> None:
        """从磁盘和数据库中删除图像及其关联文件。

        委托 ``_task_model.delete_data()`` 处理文件删除，
        同时清理数据库记录。

        Args:
            filenames: 待删除的图像文件名列表。
        """
        for filename in filenames:
            rows = self.db.query_images(f"WHERE filename='{filename}'")
            if not rows:
                continue
            info = ImageInfo.from_dict(rows[0])
            im_file = str(self.get_image_path(info))
            thumb = str(Path(self.proj_settings.name) / "data" / "thumbnails" / ("thumb_" + Path(filename).stem + ".png"))
            self._task_model.delete_data(im_file, thumb)
            self.db.delete_image(filename)

    # ═══════════════════════════════════════════════════════
    # 标签读取与解析（委托给 TaskModel）
    # ═══════════════════════════════════════════════════════

    def get_categories(self, label: str | list) -> str:
        """从标签中读取类别名称。委托给 ``_task_model.get_categories()``。"""
        return self._task_model.get_categories(label, self.classes)

    def getLabel(self, im_file: str, width: int, height: int, category: str = "") -> tuple[LabelData, LabelData | None]:
        """获取单张图像的完整标签数据。委托给 ``_task_model.get_label()``。

        这是标注画布加载图像时的**主要入口**。
        """
        return self._task_model.get_label(im_file, self.classes, self.exp_settings)

    # ── ViewModel 委托接口 ────────────────────────────────

    @property
    def class_names(self) -> list[str]:
        """类别名称列表。与 ``classes`` 等价，供 ViewModel 使用。"""
        return self.classes

    def read_label(self, im_file: str, width: int, height: int) -> LabelData:
        """读取单张图像的真值标签。委托给 ``_task_model``。

        Args:
            im_file: 图像文件路径。
            width: 图像宽度。
            height: 图像高度。

        Returns:
            标签字典。
        """
        true_label, _ = self._task_model.get_label(
            im_file, self.classes, self.exp_settings,
        )
        return true_label

    def save_label(
        self, im_file: str, instances, cls: list, width: int, height: int,
    ) -> None:
        """保存标注标签。从 instances 提取数据后委托给 ``_task_model``。

        Args:
            im_file: 图像文件路径。
            instances: QInstances 或 AnnotationInstances 实例。
            cls: 类别索引列表。
            width: 图像宽度。
            height: 图像高度。
        """
        if instances is None:
            label_data = LabelData(im_file=im_file, cls=cls)
        else:
            save_data = instances.get_save_data()
            label_data = LabelData(
                im_file=im_file,
                bboxes=save_data.get("bboxes"),
                segments=save_data.get("segments"),
                keypoints=save_data.get("keypoints"),
                cls=save_data.get("cls", cls),
            )
        self._task_model.save_label(im_file, label_data)

    def get_confusion_im_files(self) -> list[str]:
        """获取包含混淆矩阵数据的图像文件路径列表。"""
        exp_name = self.exp_settings.name if self.exp_settings else ""
        if not exp_name:
            return []
        rows = self.db.query_images(
            f"WHERE confusion_matrix_{exp_name} IS NOT NULL "
            f"AND confusion_matrix_{exp_name} != ''",
        )
        return [str(self.get_image_path(ImageInfo.from_dict(r))) for r in rows]

    # ═══════════════════════════════════════════════════════
    # 标签保存
    # ═══════════════════════════════════════════════════════

    def Save_label(
        self,
        im_file: str,
        bboxes: np.ndarray | None = None,
        segments: list[np.ndarray] | None = None,
        keypoints: np.ndarray | None = None,
        obbs: list[np.ndarray] | None = None,
        classify: np.ndarray | None = None,
        cls: list | None = None,
        cls_names: list | None = None,
        train_val: str = "no_label",
    ) -> None:
        """保存标注标签。委托给 ``_task_model.save_label()``。"""
        label_data = LabelData(
            im_file=im_file,
            bboxes=bboxes,
            segments=segments,
            keypoints=keypoints,
            cls=cls or [],
        )
        self._task_model.save_label(im_file, label_data, train_val)

    # ═══════════════════════════════════════════════════════
    # 数据集管理（划分、导入、标签索引）
    # ═══════════════════════════════════════════════════════

    def update_imgs_path_txt(self, train_val: str) -> None:
        """更新 train.txt / val.txt 图像路径索引文件。

        扫描对应划分目录下的所有有效图像，生成相对于数据集父目录的路径列表。
        该文件供 Ultralytics 训练时读取图像列表。

        Args:
            train_val: "train" 或 "val"。
        """
        parent_p = Path(self._task_model.root).parent
        txt_p = parent_p / f"{train_val}.txt"
        if train_val == "train":
            imgs_p = self.train_dir
        else:
            imgs_p = self.val_dir
        # 递归扫描所有文件
        im_files = glob_module.glob(str(imgs_p / "**"), recursive=True)
        # 转换为相对于 parent_p 的相对路径，使用 / 分隔符
        im_files = [
            "." + f.replace(str(parent_p), "").replace("\\", "/")
            for f in im_files if Path(f).suffix.replace(".", "") in IMG_FORMATS
        ]
        with open(txt_p, "w") as f:
            f.writelines(im_file + "\n" for im_file in im_files)

    def parse_external_dataset(self, dataset_path: str) -> tuple[list[str] | None, list[str] | None]:
        """解析外部数据集。委托给 ``_task_model.parse_external_dataset()``。"""
        return self._task_model.parse_external_dataset(dataset_path, self.classes, self._emit)

    def load_dataset(self, data_path: str) -> None:
        """导入外部数据集。

        先解析并验证数据集结构，再将 train/val 图像分别添加到对应划分。

        Args:
            data_path: 外部数据集根路径。
        """
        train, val = self.parse_external_dataset(data_path)
        if train:
            self.addData(train, "train")
        if val:
            self.addData(val, "val")

    def setTags(self, img_infos: list[ImageInfo]) -> None:
        """设置图像的标签（tag）并更新数据库。

        如果某个标签不再被任何图像使用，自动从数据集标签列表中移除。

        Args:
            img_infos: 待更新标签的图像信息列表。
        """
        current_tags = list(self._task_model.tags) if self._task_model else []
        modified = []  # 记录本轮修改涉及的标签
        for info in img_infos:
            tag = info.tags
            if tag not in modified:
                modified.append(tag)
            self.db.update_tag(info.filename, tag)
        # 清理孤立标签：不再被任何图像使用的标签从列表中移除
        for mt in modified:
            remaining = self.db.query_images(f"WHERE tags = '{mt}'")
            if not remaining and mt in current_tags:
                current_tags.remove(mt)
        if current_tags != (self._task_model.tags if self._task_model else []):
            if self._task_model:
                self._task_model.set_tags(current_tags)
            self._emit("tags_updated", current_tags)

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（增删改插）—— 协调 DB 与 TaskModel
    # ═══════════════════════════════════════════════════════
    # 类别操作会影响：
    # 1. data.yaml 中的 names 和 nc 字段（TaskModel 负责）
    # 2. 所有标签文件中的类别索引（TaskModel 负责，DatasetModel 提供 im_files）
    # 3. 数据库中的 categories 字段（DatasetModel 负责）
    # 4. 分类任务中的目录结构（TaskModel 负责，DatasetModel 协调图像迁移）

    # ── 辅助：解析 YOLO 图像路径 ──────────────────────────

    def _get_yolo_im_files(self) -> list[str]:
        """获取所有 YOLO train/val 图像文件的绝对路径列表。

        用于类别 CRUD 时批量重写标签文件。
        """
        img_dicts = self.db.query_images("WHERE train_val='train' OR train_val='val'")
        im_files: list[str] = []
        proj_name = self.proj_settings.name
        for d in img_dicts:
            tv = d.get("train_val", "no_label")
            if tv == "train":
                base = f"{proj_name}/data/train/images"
            elif tv == "val":
                base = f"{proj_name}/data/val/images"
            else:
                continue
            im_files.append(str(Path(base) / d["filename"]))
        return im_files

    def addClass(self, cls_name: str) -> None:
        """添加新类别。委托给 ``_task_model.on_add_class()``。"""
        self._task_model.on_add_class(cls_name)
        self._emit("images_updated", [], [], True)

    def deleteClass(self, cls: int) -> None:
        """删除指定索引的类别。

        协调流程：
        1. TaskModel 处理标签文件 / 目录（传入 im_files）
        2. DatasetModel 更新数据库 categories 字段
        """
        cls_name = self._task_model.get_class_name(cls)
        PROGRESS_BAR.start("删除种类", f"删除 {cls_name}...", [0, 2], False)
        PROGRESS_BAR.setValue(0, f"正在删除种类 {cls_name}...")

        # ── 任务特定操作（标签重写 / 目录清理）──
        im_files = self._get_yolo_im_files() if self.task != "classify" else []
        self._task_model.on_delete_class(cls, im_files)

        # ── 公共操作：修改数据库中的 categories 字段 ──
        PROGRESS_BAR.setValue(1, f"正在修改数据库种类 {cls_name}...")
        img_dicts = self.db.query_images(f"WHERE categories LIKE '%{cls_name},%'")
        img_infos: list[ImageInfo] = []
        old_im_files = []
        for d in img_dicts:
            info = ImageInfo.from_dict(d)
            old_im_files.append(str(self.get_image_path(info)))
            info.categories = info.categories.replace(cls_name + ",", "")
            self.db.changeImage(old_filename=info.filename, **info.to_dict())
            img_infos.append(info)

        self._emit("images_updated", old_im_files, img_infos, True)
        PROGRESS_BAR.setValue(2, f"删除种类 {cls_name} 完成")
        PROGRESS_BAR.close()

    def renameClass(self, cls: int, cls_name: str) -> None:
        """重命名指定索引的类别。"""
        old_name = self._task_model.get_class_name(cls)

        # ── 任务特定操作（更新 data.yaml / 重命名目录）──
        self._task_model.on_rename_class(cls, cls_name)

        # ── 公共操作：更新数据库中所有引用该类别的图像 ──
        img_dicts = self.db.query_images(f"WHERE categories LIKE '%{old_name},%'")
        img_infos: list[ImageInfo] = []
        old_im_files = []
        for d in img_dicts:
            info = ImageInfo.from_dict(d)
            old_im_files.append(str(self.get_image_path(info)))
            info.categories = info.categories.replace(old_name, cls_name)
            self.db.changeImage(old_filename=info.filename, **info.to_dict())
            img_infos.append(info)
        self._emit("images_updated", old_im_files, img_infos, True)

    def changeClass(self, cls: int, clsed: int) -> None:
        """调整类别排序。"""
        im_files = self._get_yolo_im_files()
        success = self._task_model.on_reorder_class(cls, clsed, im_files)
        if success:
            self._emit("images_updated", [], [], True)

    def insertClass(self, index: int, cls_name: str) -> None:
        """在指定位置插入新类别。"""
        PROGRESS_BAR.start("插入种类", f"插入 {cls_name}...", [0, 0], False)
        im_files = self._get_yolo_im_files()
        success = self._task_model.on_insert_class(index, cls_name, im_files)
        if success:
            self._emit("images_updated", [], [], True)
        PROGRESS_BAR.close()

    # ═══════════════════════════════════════════════════════
    # 混淆矩阵
    # ═══════════════════════════════════════════════════════

    def saveConfusion(self, experiment_name: str, confusion_matrix: list) -> np.ndarray | None:
        """保存混淆矩阵数据。

        将混淆矩阵转换为数值矩阵并持久化到：
        - 数据库（按图像记录 T:P 对应关系）
        - 实验设置（confusion 字段）
        - YAML 文件（实验的 confusion.yaml）

        Args:
            experiment_name: 实验名称。
            confusion_matrix: 混淆矩阵，格式为 confusion_matrix[pred_class][true_class]
                              = 该预测-真实类别对的图像列表。

        Returns:
            [nc, nc] 的数值混淆矩阵，输入无效时返回 None。
        """
        if not experiment_name or not confusion_matrix:
            return None
        files_confusion: dict[str, str] = {}
        classes_name = self._task_model.get_confusion_classes(self.classes)
        classes_num = len(classes_name)
        numeric = np.zeros((classes_num, classes_num))

        # ── 构建类别级和图像级的混淆记录 ──
        for pi in range(len(confusion_matrix)):
            for ti in range(len(confusion_matrix[pi])):
                numeric[pi, ti] = len(confusion_matrix[pi][ti])
                confusion = f"T:{classes_name[ti]}-P:{classes_name[pi]},"
                for im_file in confusion_matrix[pi][ti]:
                    # slice 模式：恢复原始文件名
                    if self.exp_settings.get("slice", False):
                        im_file = str(Path(im_file).with_stem(
                            Path(im_file).stem.rsplit("_", 1)[0]
                        )).replace("slice_data", "dataset")
                    im_file_rel = remove_project_from_path(im_file, self.proj_settings)
                    # 避免重复累加同一图像的同一混淆对
                    if im_file_rel in files_confusion and confusion in files_confusion[im_file_rel]:
                        continue
                    files_confusion.setdefault(im_file_rel, "")
                    files_confusion[im_file_rel] += confusion

        # ── 持久化 ──
        for im_file, conf_data in files_confusion.items():
            self.db.updateConfusionMatrix(im_file, experiment_name, conf_data)

        self.exp_settings.update({"confusion": numeric.tolist()})
        yaml_save(self.exp_settings.confusion_path, {})
        return numeric

    # ═══════════════════════════════════════════════════════
    # 统计信息
    # ═══════════════════════════════════════════════════════

    def get_class_counts(self) -> dict[str, int]:
        """统计各类别的图像数量。

        遍历数据库中的所有图像信息，解析 categories 字段。

        Returns:
            {类别名: 图像数量} 映射，包含 "no_label" 类别。
        """
        counts: dict[str, int] = {}
        for info in self.img_infos():
            cats = info.categories if info.categories else "no_label"
            for c in (cats.split(",") if cats else ["no_label"]):
                c = c.strip()
                if c:
                    counts[c] = counts.get(c, 0) + 1
        return counts

    def get_train_val_counts(self) -> dict[str, int]:
        """统计各数据划分的图像数量。

        Returns:
            {"train": N, "val": N, "no_label": N} 映射。
        """
        counts = {"train": 0, "val": 0, "no_label": 0}
        for info in self.img_infos():
            tv = info.train_val if info.train_val else "no_label"
            counts[tv] = counts.get(tv, 0) + 1
        return counts
