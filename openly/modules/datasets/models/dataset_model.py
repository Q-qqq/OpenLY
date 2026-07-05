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

from openly.share.datamodel.AnnotationInstances import AnnotationInstances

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
        self._task_model = task_cls(project_path)
        # 数据库文件存放在项目 data/ 子目录下
        self.db.set_db_path(str(Path(project_path) / "data" / "data.db"))



    # ═══════════════════════════════════════════════════════
    # 数据集属性（路径 & 元数据）
    # ═══════════════════════════════════════════════════════

    @property
    def classes(self) -> list[str]:
        """类别名称列表。委托给 ``_task_model.names``。"""
        return self._task_model.names if self._task_model else []

    def get_train_val_dir(self, train_val: str) -> Path:
        """根据划分类型返回对应的数据目录。

        Args:
            train_val: "train" | "val" | 其他（默认返回 no_label 目录）。

        Returns:
            对应的 Path 对象。
        """
        if train_val == "train":
            return self._task_model.get_train_dir()
        elif train_val == "val":
            return self._task_model.get_val_dir()
        p = Path(self.proj_settings.name) / "data" / "no_label"
        p.mkdir(parents=True, exist_ok=True)
        return p
    # ═══════════════════════════════════════════════════════
    # 图像 I/O（读取、缩略图、文件发现）
    # ═══════════════════════════════════════════════════════

    def img_infos(self) -> list[ImageInfo]:
        """从数据库查询所有图像信息并转换为 ImageInfo 列表。"""
        return [ImageInfo.from_dict(r) for r in self.db.query_images()]

    def _get_thumbnail_path(self, im_file: str) -> Path:
        """根据原图路径计算缩略图存储路径。

        缩略图存放在 ``<项目>/data/thumbnails/thumb_<原图名>.png``。
        """
        thumb_dir = Path(self.proj_settings.name) / "data" / "thumbnails"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        return thumb_dir / ("thumb_" + Path(im_file).stem + ".png")

    def _save_thumbnail(self, img: np.ndarray, im_file: str, h: int, w: int) -> Path:
        """生成并保存缩略图（如不存在）。

        缩略图缩放策略：将最大边缩放到 200 像素。

        Args:
            img: 已读取的图像数组。
            im_file: 原图路径（用于生成缩略图文件名）。
            h: 原图高度。
            w: 原图宽度。

        Returns:
            thumb_path: 缩略图路径。
        """
        thumb_path = self._get_thumbnail_path(im_file)
        if not thumb_path.exists():
            # 计算缩放比例，使最大边不超过 200px
            s = min(200 / h, 200 / w) if h > 0 and w > 0 else 1.0
            thumb = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(thumb_path), thumb)
        return thumb_path
    
    
    def _delete_thumbnail(self, im_file: str) -> None:
        """删除指定图像的缩略图文件（如存在）。"""
        thumb = self._get_thumbnail_path(im_file)
        if thumb.exists():
            os.remove(str(thumb))

    def get_img_info(self, im_file: str) -> ImageInfo:
        """获取单张图像的完整信息。

        从数据库查询已有记录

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

    def create_img_info(self, im_file: str, h: int, w: int, train_val: str = "no_label") -> ImageInfo:
        """为新添加的图像创建 ImageInfo。

        用于 ``addImage`` 中新复制文件的元数据初始化（此时文件尚未入库）。

        Args:
            im_file: 图像文件绝对路径。
            h: 原图高度。
            w: 原图宽度。
            train_val: 数据划分（"train" | "val" | "no_label"）。

        Returns:
            新创建的 ImageInfo 实例。
        """
        info = ImageInfo(
            filename=Path(im_file).name,
            width=w,
            height=h,
            last_modified=os.path.getmtime(im_file),
            categories="",
            train_val=train_val,
            added_date=time.time(),
        )
        return info

    def get_image_full_path(self, info: ImageInfo) -> Path:
        """从 ImageInfo 的 filename 和 train_val 推导图像全路径。

        train / val 委托给 ``_task_model.get_image_fill_path()``，
        no_label 由本方法自行拼接。

        Args:
            info: ImageInfo 实例（需包含 filename、train_val、categories）。

        Returns:
            图像文件的绝对 Path。
        """
        if info.train_val in ("train", "val"):
            return self._task_model.get_image_fill_path(
                info.filename, info.train_val, info.categories,
            )
        # no_label：自行拼接路径
        return self.get_train_val_dir("no_label") / info.filename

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

    def addImage(self, im_files: list[str], train_val: str = "no_label") -> None:
        """批量添加图像到数据集。

        流程：
        1. 格式化路径并过滤无效文件
        2. 批量查重（已存在于数据库中的跳过）
        3. train / val：委托 ``_task_model.add_image()`` 并行复制图像及标签
        4. no_label：由 ``DatasetModel`` 直接复制图像
        5. 写入数据库并触发回调

        Args:
            im_files: 待添加的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "no_label"）。
        """
        im_files = format_im_files(im_files)

        if not im_files:
            self._emit("tip", "没有可添加的文件")
            return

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

        # ── 选择 wrapper：文件操作 ──
        if train_val == "no_label":
            func = self._copy_to_no_label
            iterable = [(f,) for f in new_files]
        else:
            func = self._task_model.add_image
            iterable = [
                (ImageInfo(filename=f, categories=Path(f).parent.name), train_val)
                for f in new_files
            ]

        # ── 并行复制并写入数据库 ──
        PROGRESS_BAR.start(f"加载图像：{train_val}", "Start...", [0, len(new_files)], True)
        img_infos: list[ImageInfo] = []

        with ThreadPool(NUM_THREADS) as pool:
            new_im_files = pool.starmap(func=func, iterable=iterable)
            for i, new_im_file in enumerate(new_im_files):
                img = cv2_readimg(new_im_file)
                h, w = img.shape[:2]
                self._save_thumbnail(img, new_im_file, h, w)
                info = self.create_img_info(new_im_file, h, w, train_val)
                img_infos.append(info)
                self.db.addImage(**info.to_dict())
                PROGRESS_BAR.setValue(i + 1, f"{Path(new_files[i]).name} -> {info.filename}")
                if PROGRESS_BAR.isStop():
                    break

        self._emit("images_added", img_infos)
        PROGRESS_BAR.close()

    # ── ThreadPool wrapper：no_label 文件复制 ──

    def _copy_to_no_label(self, im_file: str) -> str:
        """在线程池中执行：复制图像到 no_label 目录。"""
        import shutil
        no_label_dir = self.get_train_val_dir("no_label")
        new_path = str(Path(no_label_dir) / Path(im_file).name)
        shutil.copy(im_file, new_path)
        return new_path

    def changeImage(
        self, img_infos: list[ImageInfo], train_val: str
    ) -> list[str]:
        """批量移动图像到指定数据划分。

        - train / val：委托 ``_task_model.change_image()`` 处理图像及标签迁移。
        - no_label：由 ``DatasetModel`` 先将图像移到 no_label 目录，
          再调用 ``_task_model.delete_image()`` 清理原位置的标签文件。

        文件移动与 ImageInfo 构造在 ``ThreadPool`` 中并行完成，
        DB 写入在结果收集时顺序执行。

        Args:
            img_infos: 待移动的图像信息列表。
            train_val: 目标划分（"train" | "val" | "no_label"）。

        Returns:
            移动后图像文件路径列表。
        """
        PROGRESS_BAR.start(f"To {train_val}", "Start...", [0, len(img_infos)], True)

        # ── 选择 wrapper：文件操作 + ImageInfo 构造 ──
        if train_val == "no_label":
            func = self._move_to_no_label
            iterable = [
                (info, str(self.get_image_full_path(info)))
                for info in img_infos
            ]
        else:
            func = self._task_model.change_image
            iterable = [
                (str(self.get_image_full_path(info)), train_val)
                for info in img_infos
            ]

        # ── 并行：文件移动 + ImageInfo 构造 ──

        with ThreadPool(NUM_THREADS) as pool:
            new_image_paths = pool.starmap(func=func, iterable=iterable)
            for i, new_image_path in enumerate(new_image_paths):
                img_info = img_infos[i]
                img_info.train_val = train_val
                self.db.changeImage(old_filename=img_info.filename, **img_info.to_dict())
                PROGRESS_BAR.setValue(i + 1, f"{img_info.filename} -> {train_val}")
                if PROGRESS_BAR.isStop():
                    break

        PROGRESS_BAR.close()
        return [str(self.get_image_full_path(i)) for i in img_infos]

    # ── ThreadPool wrapper：文件操作 ──


    def _move_to_no_label(
        self, info: ImageInfo, old_im_file: str
    ) -> str:
        """在线程池中执行：移到 no_label + 清理 task model 资产。"""
        import shutil

        if info.train_val == "no_label":
            return info

        no_label_dir = self.get_train_val_dir("no_label")
        new_image_path = Path(no_label_dir) / Path(old_im_file).name
        shutil.move(old_im_file, str(new_image_path))

        self._delete_thumbnail(old_im_file)
        self._task_model.delete_image(info)
        return new_image_path



    def deleteImage(self, filenames: list[str]) -> None:
        """从磁盘和数据库中删除图像及其关联文件。

        no_label 由 DatasetModel 直接删除图像文件，
        train/val 委托 ``_task_model.delete_image()`` 处理图像及标签文件。
        缩略图统一由 DatasetModel 层清理。
        文件删除在 ThreadPool 中并行执行。

        Args:
            filenames: 待删除的图像文件名列表。
        """
        # ── 收集所有 ImageInfo ──
        infos: list[ImageInfo] = []
        for filename in filenames:
            rows = self.db.query_images(f"WHERE filename='{filename}'")
            if rows:
                infos.append(ImageInfo.from_dict(rows[0]))

        if not infos:
            return

        # ── 并行删除文件 ──
        PROGRESS_BAR.start("删除样本", "Start...", [0, len(infos)], True)

        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=self._delete_one_image, iterable=infos)
            for i, _ in enumerate(results):
                self.db.delete_image(infos[i].filename)
                PROGRESS_BAR.setValue(i + 1, f"删除 {infos[i].filename}")
                if PROGRESS_BAR.isStop():
                    break

        PROGRESS_BAR.close()
    
    def _delete_one_image(self, info: ImageInfo) -> None:
        """在线程池中执行：删除缩略图、图像及标签文件。

        no_label 由 DatasetModel 直接删除图像，
        train/val 委托 ``_task_model.delete_image()`` 处理。
        """
        im_file = str(self.get_image_full_path(info))
        self._delete_thumbnail(im_file)
        if info.train_val in ("train", "val"):
            self._task_model.delete_image(info)
        else:
            if Path(im_file).exists():
                os.remove(im_file)

    # ═══════════════════════════════════════════════════════
    # 标签读取与解析（委托给 TaskModel）
    # ═══════════════════════════════════════════════════════

    def getLabel(self, im_file: str, width: int, height: int, category: str = "") -> tuple[AnnotationInstances, AnnotationInstances | None]:
        """获取单张图像的完整标签数据。委托给 ``_task_model``。

        这是标注画布加载图像时的**主要入口**。
        """
        # ── 从 im_file 构造 ImageInfo ──
        p = Path(im_file)
        parts = p.parts
        train_val = "no_label"
        if "train" in parts:
            train_val = "train"
        elif "val" in parts or "validation" in parts:
            train_val = "val"
        img_info = ImageInfo(filename=p.name, train_val=train_val, categories=category)

        # ── 真实标签 ──
        true_label = self._task_model.get_true_label(img_info)
        true_label.ori_shape = (height, width)

        # ── 预测标签 ──
        pred_label = None
        if self.exp_settings:
            pred_label_dir = str(self.exp_settings.path / "labels")
            pred_label = self._task_model.get_pred_label(img_info, pred_label_dir)
            if pred_label is not None:
                pred_label.ori_shape = (height, width)

        return true_label, pred_label

    # ── ViewModel 委托接口 ────────────────────────────────

    def save_label(
        self, im_file: str, instances, cls: list, width: int, height: int,
    ) -> None:
        """保存标注标签。直接委托给 ``_task_model``。

        Args:
            im_file: 图像文件路径。
            instances: QInstances 或 AnnotationInstances 实例。
            cls: 类别索引列表。
            width: 图像宽度。
            height: 图像高度。
        """
        if instances is None:
            inst = AnnotationInstances(im_file=im_file)
        else:
            inst = instances
        self._task_model.save_label(im_file, inst)

    def get_confusion_im_files(self) -> list[str]:
        """获取包含混淆矩阵数据的图像文件路径列表。"""
        exp_name = self.exp_settings.name if self.exp_settings else ""
        if not exp_name:
            return []
        rows = self.db.query_images(
            f"WHERE confusion_matrix_{exp_name} IS NOT NULL "
            f"AND confusion_matrix_{exp_name} != ''",
        )
        return [str(self.get_image_full_path(ImageInfo.from_dict(r))) for r in rows]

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
        """保存标注标签。从 save_data 原始数组构造 AnnotationInstances 后委托给 ``_task_model.save_label()``。

        bboxes 为 xywh 归一化格式（来自 Bboxes.get_save_data），需转为 xyxy。
        """
        from openly.share.datamodel.LYBox import Box, Bboxes
        from openly.share.datamodel.LYSegment import Segment, Segments
        from openly.share.datamodel.LYKeyPoint import KeyPoint, KeyPoints
        from openly.share.datamodel.LYOBB import OBB, OBBS

        names_dict = {i: name for i, name in enumerate(cls_names)} if cls_names else {}
        cls_list = cls or []

        # ── 构造 Bboxes（xywh → xyxy） ──
        boxes_obj = None
        if bboxes is not None and len(bboxes) > 0:
            box_list: list[Box] = []
            for i, row in enumerate(bboxes):
                cx, cy, w, h = row[0], row[1], row[2], row[3]
                x1, y1 = cx - w / 2, cy - h / 2
                x2, y2 = cx + w / 2, cy + h / 2
                c = cls_list[i] if i < len(cls_list) else -1
                box_list.append(Box(x1, y1, x2, y2, cls=c))
            boxes_obj = Bboxes(box_list)

        # ── 构造 Segments ──
        segs_obj = None
        if segments is not None and len(segments) > 0:
            seg_list: list[Segment] = []
            for i, pts_flat in enumerate(segments):
                pts = pts_flat.reshape(-1, 2)
                c = cls_list[i] if i < len(cls_list) else -1
                seg_list.append(Segment(pts, cls=c))
            segs_obj = Segments(seg_list)

        # ── 构造 KeyPoints ──
        kps_obj = None
        if keypoints is not None and len(keypoints) > 0:
            kp_list: list[KeyPoint] = []
            for i, row in enumerate(keypoints):
                kp_pts = row.reshape(-1, 3)
                c = cls_list[i] if i < len(cls_list) else -1
                kp_list.append(KeyPoint(kp_pts, cls=c))
            kps_obj = KeyPoints(kp_list)

        # ── 构造 OBBS ──
        obbs_obj = None
        if obbs is not None and len(obbs) > 0:
            obb_list: list[OBB] = []
            for i, pts_flat in enumerate(obbs):
                pts = pts_flat.reshape(-1, 2)
                c = cls_list[i] if i < len(cls_list) else -1
                obb_list.append(OBB(pts, cls=c))
            obbs_obj = OBBS(obb_list)

        inst = AnnotationInstances(
            bboxes=boxes_obj,
            segments=segs_obj,
            keypoints=kps_obj,
            obbs=obbs_obj,
            normalized=True,
            names=names_dict,
            im_file=im_file,
        )
        self._task_model.save_label(im_file, inst, train_val)

    # ═══════════════════════════════════════════════════════
    # 数据集管理（划分、导入、标签索引）
    # ═══════════════════════════════════════════════════════

    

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
            self.addImage(train, "train")
        if val:
            self.addImage(val, "val")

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
            old_im_files.append(str(self.get_image_full_path(info)))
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
            old_im_files.append(str(self.get_image_full_path(info)))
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
